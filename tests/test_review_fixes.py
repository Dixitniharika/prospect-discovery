"""Regression tests for defects found in the code review."""
import asyncio

import httpx
import pytest

from app.schemas import Location, QueryIntent, RawProfile
from app.services import profile_extractor
from app.services.llm_service import LLMService
from app.services.query_service import QueryUnderstandingService, _coerce_llm_intent, heuristic_parse
from app.utils import metrics, robots
from app.utils.cache import TTLCache
from app.utils.normalizers import detect_platform, is_social_host, normalize_url
from app.utils.validators import extract_whatsapp, normalize_whatsapp

INTENT = QueryIntent(interest="Restaurant", audience="Restaurant owners", target_type="business",
                     location=Location(city="Dubai", country="UAE"), keywords=["restaurant"])


# ---------- URL canonicalisation ----------
@pytest.mark.parametrize("url", [
    "https://www.facebook.com/sharer.php?u=x", "https://facebook.com/sharer/sharer.php", "https://m.facebook.com/tr",
    "https://facebook.com/l.php?u=x", "https://facebook.com/pages/create", "https://twitter.com/intent/tweet",
    "https://x.com/settings", "https://instagram.com/about", "https://chat.whatsapp.com/AbCdEf",
])
def test_share_and_system_links_are_not_profiles(url):
    assert detect_platform(url)[1] is None


def test_case_and_subdomain_canonicalisation():
    assert normalize_url("https://uk.linkedin.com/in/John-Smith/") == "https://linkedin.com/in/john-smith"
    assert normalize_url("https://mobile.twitter.com/JohnDoe") == "https://x.com/johndoe"
    assert normalize_url("https://youtube.com/channel/UCabC") == "https://youtube.com/channel/UCabC"  # id kept
    assert normalize_url("https://de.example.com/x") == "https://de.example.com/x"  # non-social host untouched
    assert normalize_url("https://facebook.com/profile.php?id=42&sk=about") == "https://facebook.com/profile.php?id=42"


@pytest.mark.parametrize("url,social", [("https://fedex.com", False), ("https://ottawa.ca", False),
                                        ("https://box.com", False), ("https://uk.linkedin.com/in/a", True)])
def test_social_host_detection_has_no_substring_false_positives(url, social):
    assert is_social_host(url) is social


# ---------- WhatsApp ----------
def test_whatsapp_canonicalised_and_validated():
    assert normalize_whatsapp("https://api.whatsapp.com/send?phone=919825012345&text=hi") == \
        "https://wa.me/919825012345"
    assert normalize_whatsapp("https://wa.me/123") is None            # invalid number
    assert normalize_whatsapp("https://chat.whatsapp.com/AbC") is None  # group invite
    assert extract_whatsapp("https://wa.me/971501234567 https://wa.me/+971501234567") == \
        ["https://wa.me/971501234567"]


# ---------- query parsing ----------
@pytest.mark.parametrize("q,city,state,country", [
    ("Yoga teachers in Riyadh Saudi Arabia", "Riyadh", None, "Saudi Arabia"),
    ("Startup founders in India", None, None, "India"),
    ("Chefs based in Paris, France", "Paris", None, "France"),
    ("Dentists in Austin, Texas, USA", "Austin", "Texas", "USA"),
])
def test_heuristic_locations(q, city, state, country):
    loc = heuristic_parse(q).location
    assert (loc.city, loc.state, loc.country) == (city, state, country)


def test_llm_intent_is_repaired_not_discarded():
    d = _coerce_llm_intent({"interest": "Cricket", "audience": "Cricket fans", "location": None,
                            "target_type": "people", "keywords": "cricket", "search_queries": ["a", 3, None]})
    q = QueryIntent(**d)
    assert q.location.city is None and q.target_type == "any" and q.keywords == [] and q.search_queries == ["a", "3"]


# ---------- time budgets ----------
class SlowLLM:
    name, model = "slow", "gpt-4o-mini"

    async def complete_json(self, *a):
        await asyncio.sleep(5)


def test_llm_provider_deadline_falls_back_to_heuristic():
    m = metrics.start_request()
    qs = QueryUnderstandingService(LLMService([SlowLLM()], timeout=0.05), TTLCache())
    intent = asyncio.run(qs.understand("Cricket lovers in Ahmedabad India"))
    assert intent.source == "heuristic" and "intent_heuristic_fallback" in m.degraded


def test_enrichment_stage_deadline(monkeypatch):
    async def slow(client, cache, p, intent):
        await asyncio.sleep(5)

    monkeypatch.setattr(profile_extractor, "enrich_from_website", slow)
    profs = [RawProfile(platform="Website", url=f"https://s{i}.example", name="x", source_url="s",
                        discovered_via="t") for i in range(3)]

    async def run():
        t = asyncio.get_running_loop().time()
        await profile_extractor.enrich_many(None, TTLCache(), profs, INTENT, limit=3, deadline=0.1)
        return asyncio.get_running_loop().time() - t

    assert asyncio.run(run()) < 1


# ---------- robots.txt + enrichment policy ----------
def _mock_client(routes: dict[str, httpx.Response]):
    def handler(req: httpx.Request):
        return routes.get(str(req.url), httpx.Response(404))
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture
def public_dns(monkeypatch):
    async def ok(url):
        return None
    monkeypatch.setattr("app.utils.safe_fetch.assert_public_url", ok)


def test_robots_disallow_is_respected(public_dns):
    async def run():
        async with _mock_client({"https://shop.example/robots.txt": httpx.Response(
                200, text="User-agent: *\nDisallow: /", headers={"content-type": "text/plain"})}) as c:
            return await robots.is_allowed(c, TTLCache(), "https://shop.example/", "UA")
    assert asyncio.run(run()) is False


def test_robots_5xx_means_disallow_and_404_means_allow(public_dns):
    async def run(status):
        async with _mock_client({"https://a.example/robots.txt": httpx.Response(status)}) as c:
            return await robots.is_allowed(c, TTLCache(), "https://a.example/", "UA")
    assert asyncio.run(run(503)) is False and asyncio.run(run(404)) is True


def test_enrichment_contact_policy(public_dns):
    html = """<html><head><meta name="description" content="Best restaurant in Dubai"></head><body>
      <a href="mailto:hello@grill.example">mail</a>
      Built by webdesign@agency.example — reach us at info@grill.example
      <a href="https://www.facebook.com/sharer.php?u=x">share</a>
      <a href="https://instagram.com/GrillDubai">ig</a>
      <a href="https://chat.whatsapp.com/XYZ">group</a>
      <a href="https://api.whatsapp.com/send?phone=971501234567">wa</a>
    </body></html>"""
    routes = {"https://grill.example/": httpx.Response(200, text=html, headers={"content-type": "text/html"})}
    prof = RawProfile(platform="Website", url="https://grill.example/", name="Grill", source_url="s",
                      discovered_via="t")

    async def run():
        async with _mock_client(routes) as c:
            await profile_extractor.enrich_from_website(c, TTLCache(), prof, INTENT)
    asyncio.run(run())
    assert set(prof.emails) == {"hello@grill.example", "info@grill.example"}  # 3rd-party agency email dropped
    assert prof.whatsapp == ["https://wa.me/971501234567"]                     # group invite dropped
    assert prof.linked_urls == ["https://instagram.com/grilldubai"]           # share widget dropped
    assert prof.location_hint == "Dubai, UAE"


def test_degraded_flag_when_budget_exhausted(make_client):
    from app.providers.search import SearchResult
    routes = {"site:linkedin": [SearchResult("Ann Lee - Restaurant owner | LinkedIn",
                                             "https://linkedin.com/in/annlee", "Restaurant owner in Dubai", "q")]}
    with make_client(routes, request_budget_seconds=0.001, fetch_websites_for_contacts=True) as c:
        d = c.post("/prospect-discovery", json={"query": "Restaurant owners in Dubai UAE"}).json()
    assert "enrich_skipped_budget" in d["meta"]["degraded"] and d["total_prospects"] == 1


# ---------- found in live end-to-end run ----------
def test_official_site_merges_with_its_own_profile_and_no_link_is_duplicated():
    from app.services.deduplication_service import consolidate
    from app.services.response_builder import build_links
    site = RawProfile(platform="Website", url="https://python.org/", name="Welcome to Python.org", source_url="s",
                      discovered_via="t", linked_urls=["https://linkedin.com/company/python-software-foundation"])
    li = RawProfile(platform="LinkedIn", url="https://linkedin.com/company/python-software-foundation",
                    name="Python Software Foundation", handle="python-software-foundation", source_url="s",
                    discovered_via="t")
    assert len(consolidate([site, li])) == 1
    other = RawProfile(platform="Website", url="https://agency.example/", name="Agency", source_url="s",
                       discovered_via="t", linked_urls=["https://instagram.com/client"])
    links = build_links([other], claimed=frozenset({"https://instagram.com/client"}))
    assert [link.platform for link in links] == ["Google"]


def test_welcome_prefix_stripped_from_titles():
    from app.utils.normalizers import name_from_title
    assert name_from_title("Welcome to Python.org") == "Python.org"
    assert name_from_title("Home | Acme Grill Dubai") is None  # generic page title -> no invented name

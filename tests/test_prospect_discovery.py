import pytest

from app.providers.search import SearchResult
from app.schemas import Location, QueryIntent, RawProfile
from app.services.deduplication_service import consolidate
from app.services.query_service import InvalidQueryError, heuristic_parse
from app.utils.normalizers import detect_platform, name_from_title
from app.utils.validators import extract_emails, extract_phones, extract_whatsapp

INTENT = QueryIntent(interest="Football", audience="Football lovers",
                     location=Location(city="Washington DC", state="District of Columbia", country="USA"),
                     keywords=["football", "nfl", "soccer"], location_aliases=["dc", "d.c."])


# ---------- query understanding ----------
@pytest.mark.parametrize("q,city,country", [
    ("Football lovers in Washington DC in USA", "Washington DC", "USA"),
    ("Startup founders in London UK", "London", "UK"),
    ("Restaurant owners in Dubai UAE", "Dubai", "UAE"),
    ("Cricket lovers in Ahmedabad India", "Ahmedabad", "India"),
])
def test_heuristic_parse(q, city, country):
    i = heuristic_parse(q)
    assert i.location.city == city and i.location.country == country


def test_heuristic_rejects_gibberish():
    with pytest.raises(InvalidQueryError):
        heuristic_parse("lovers in ??")


# ---------- validators ----------
def test_email_and_phone_validation():
    assert extract_emails("mail john@acme.io or x@example.com") == ["john@acme.io"]
    assert extract_phones("call (202) 456-1111 now", "US") == ["+12024561111"]
    assert extract_phones("order id 12345678901234567890", "US") == []
    assert extract_phones("Ph: +91 98250 12345", "IN") == ["+919825012345"]
    assert extract_whatsapp("chat https://wa.me/971501234567.") == ["https://wa.me/971501234567"]


def test_detect_platform():
    assert detect_platform("https://www.linkedin.com/in/john-smith-1234abcd/") == ("LinkedIn", "john-smith-1234abcd")
    assert detect_platform("https://twitter.com/johnsmith")[0] == "X"
    assert detect_platform("https://x.com/johnsmith/status/1")[1] is None
    assert detect_platform("https://www.instagram.com/p/abc/")[1] is None
    assert detect_platform("https://www.threads.net/@john")[1] == "@john"
    assert name_from_title("John Smith - Founder - Acme | LinkedIn") == "John Smith"
    assert name_from_title("John Smith (@jsmith) • Instagram photos and videos") == "John Smith"


# ---------- dedup ----------
def _rp(platform, url, name, handle=None, **kw):
    return RawProfile(platform=platform, url=url, name=name, handle=handle, source_url=url,
                      discovered_via="test", **kw)


def test_consolidation_rules():
    profs = [
        _rp("LinkedIn", "https://linkedin.com/in/jsmithdc", "John Smith", "jsmithdc"),
        _rp("Instagram", "https://instagram.com/jsmithdc", "John Smith", "jsmithdc"),
        _rp("Website", "https://jsmith.com", "John Smith", linked_urls=["https://x.com/jsmith_fb"]),
        _rp("X", "https://x.com/jsmith_fb", "John Smith", "jsmith_fb"),
        _rp("Facebook", "https://facebook.com/john.smith.99", "John Smith", "john.smith.99"),  # same name only
    ]
    groups = consolidate(profs)
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 2, 2]  # name-only match NOT merged


def test_site_linking_to_other_entity_not_merged():
    profs = [
        _rp("Website", "https://pixelagency.com", "Pixel Agency", linked_urls=["https://instagram.com/joespizza"]),
        _rp("Instagram", "https://instagram.com/joespizza", "Joe's Pizza", "joespizza"),
    ]
    assert len(consolidate(profs)) == 2


def test_names_compatible_rules():
    from app.services.deduplication_service import names_compatible
    assert names_compatible("Jane Doe Consulting", "Jane Doe")
    assert names_compatible("acmedigital", "Acme Digital")
    assert not names_compatible("Al", "Alice")
    assert not names_compatible("John Smith", "Jane Smith", 88)


# ---------- API (search mocked, no LLM) ----------
FAKE = {
    "linkedin": [SearchResult("Mike Doe - DC United Supporter | LinkedIn", "https://www.linkedin.com/in/mikedoe",
                              "Washington DC · Huge football fan, NFL season ticket holder", "q")],
    "instagram": [SearchResult("Mike Doe (@mikedoe) • Instagram photos", "https://www.instagram.com/mikedoe/",
                               "Football | DC | mike@doe-sports.com", "q")],
    "other": [SearchResult("Top 10 football bars in DC", "https://news.example/top-10", "list", "q")],
}


ROUTES = {"site:linkedin": FAKE["linkedin"], "site:instagram": FAKE["instagram"], "": FAKE["other"]}


@pytest.fixture
def client(make_client):
    with make_client(ROUTES) as c:
        yield c


def test_endpoint(client):
    r = client.post("/prospect-discovery", json={"query": "Football lovers in Washington DC in USA"})
    assert r.status_code == 200
    d = r.json()
    assert d["success"] and d["total_prospects"] == 1
    p = d["prospects"][0]
    plats = {l["platform"] for l in p["social_link"]}
    assert {"LinkedIn", "Instagram", "Email"} <= plats
    assert p["name"] == "Mike Doe"
    assert p["verification"] == "verified"
    assert d["meta"]["search_calls"] > 0 and r.headers["x-request-id"] == d["meta"]["request_id"]


def test_repeat_query_served_from_cache(client):
    body = {"query": "Football lovers in Washington DC in USA"}
    client.post("/prospect-discovery", json=body)
    n = len(client.provider.calls)
    d = client.post("/prospect-discovery", json=body).json()
    assert len(client.provider.calls) == n and d["meta"]["search_calls"] == 0 and d["meta"]["cache_hits"] > 0


def test_invalid_query(client):
    r = client.post("/prospect-discovery", json={"query": "  "})
    assert r.status_code == 422 and r.json()["success"] is False


def test_no_search_provider_graceful(make_client):
    from fastapi.testclient import TestClient

    from app.container import build_container
    from app.main import create_app
    from tests.conftest import make_settings
    with TestClient(create_app(container=build_container(make_settings(), search_provider=None))) as c:
        r = c.post("/prospect-discovery", json={"query": "Startup founders in London UK"})
    d = r.json()
    assert r.status_code == 503 and d["success"] is False and all(p["status"] == "skipped" for p in d["platforms"])

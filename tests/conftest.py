"""Shared fixtures: build the real app with fake providers injected through the composition root
(no monkeypatching of internals)."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.container import build_container
from app.main import create_app
from app.providers.llm import LLMResult
from app.providers.search import SearchResult


class FakeSearchProvider:
    name = "fake"

    def __init__(self, routes: dict[str, list[SearchResult]] | None = None):
        self.routes = routes or {}
        self.calls: list[str] = []

    async def search(self, q, gl, num):
        self.calls.append(q)
        for needle, rows in self.routes.items():
            if needle in q:
                return rows
        return []


class FakeLLM:
    def __init__(self, name="fake", responses=None, fail=False, model="gpt-4o-mini"):
        self.name, self.model, self.fail = name, model, fail
        self.responses = list(responses or [])
        self.calls = 0

    async def complete_json(self, system, user, max_tokens):
        from app.services.http import UpstreamError
        self.calls += 1
        if self.fail:
            raise UpstreamError("down")
        return LLMResult(self.responses.pop(0), self.model, 100, 50)


def make_settings(**kw) -> Settings:
    base = dict(llm_provider="none", llm_fallback_providers="", fetch_websites_for_contacts=False,
                llm_relevance_check=False, _env_file=None)
    return Settings(**(base | kw))


@pytest.fixture
def make_client():
    def _make(search_routes=None, llm_providers=None, **settings_kw):
        s = make_settings(**settings_kw)
        provider = FakeSearchProvider(search_routes)
        container = build_container(s, search_provider=provider, llm_providers=llm_providers or [])
        c = TestClient(create_app(container=container))
        c.provider = provider
        return c

    return _make

"""Web-search provider adapters (Strategy pattern). Google is the discovery source; the adapter decides
*which authorized Google API* is used."""
from dataclasses import asdict, dataclass
from typing import Protocol

import httpx

from app.services.http import request_json


@dataclass
class SearchResult:
    title: str
    link: str
    snippet: str
    query: str

    def to_dict(self) -> dict:
        return asdict(self)


class SearchProvider(Protocol):
    name: str

    async def search(self, q: str, gl: str | None, num: int) -> list[SearchResult]: ...


class SerperProvider:
    """serper.dev – Google SERP API."""
    name = "serper"

    def __init__(self, client: httpx.AsyncClient, api_key: str):
        self.client, self.key = client, api_key

    async def search(self, q: str, gl: str | None, num: int) -> list[SearchResult]:
        body = {"q": q, "num": num} | ({"gl": gl} if gl else {})
        data = await request_json(self.client, "POST", "https://google.serper.dev/search", json=body,
                                  headers={"X-API-KEY": self.key})
        return [SearchResult(r.get("title", ""), r["link"], r.get("snippet", ""), q)
                for r in data.get("organic", []) if r.get("link")]


class GoogleCSEProvider:
    """Google Programmable Search Engine JSON API (official)."""
    name = "google_cse"

    def __init__(self, client: httpx.AsyncClient, api_key: str, cx: str):
        self.client, self.key, self.cx = client, api_key, cx

    async def search(self, q: str, gl: str | None, num: int) -> list[SearchResult]:
        params = {"cx": self.cx, "q": q, "num": min(num, 10)} | ({"gl": gl} if gl else {})
        data = await request_json(self.client, "GET", "https://www.googleapis.com/customsearch/v1", params=params,
                                  headers={"x-goog-api-key": self.key})  # key in header, never in URL/logs
        return [SearchResult(r.get("title", ""), r["link"], r.get("snippet", ""), q)
                for r in data.get("items", []) if r.get("link")]


def build_search_provider(client: httpx.AsyncClient, settings) -> SearchProvider | None:
    if settings.search_provider == "google_cse":
        if settings.google_cse_api_key and settings.google_cse_cx:
            return GoogleCSEProvider(client, settings.google_cse_api_key, settings.google_cse_cx)
        return None
    return SerperProvider(client, settings.serper_api_key) if settings.serper_api_key else None

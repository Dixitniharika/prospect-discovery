"""Live pre-deployment check of every external dependency, using the real keys in .env.

    python scripts/check_providers.py            # exit code 0 = everything required works

Checks (each with the exact request format the app uses):
  * TLS trust store can reach every API host
  * every configured LLM provider: model lookup + one tiny JSON completion (costs < $0.0001)
  * search provider: one real query (1 Serper credit) and that results parse
  * YouTube Data API (if YOUTUBE_API_KEY): one channel search (100 quota units)
  * website fetch path: robots.txt + one public page through the SSRF-safe fetcher
"""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import Settings  # noqa: E402
from app.container import build_container  # noqa: E402
from app.services.http import UpstreamError, request_json  # noqa: E402
from app.utils.cache import TTLCache  # noqa: E402
from app.utils.robots import is_allowed  # noqa: E402
from app.utils.safe_fetch import safe_get  # noqa: E402

RESULTS: list[tuple[str, bool, bool, str]] = []  # name, required, ok, detail


def record(name: str, required: bool, ok: bool, detail: str) -> None:
    RESULTS.append((name, required, ok, detail))
    print(f"{'PASS' if ok else ('FAIL' if required else 'WARN')}  {name:<38} {detail}")


async def main() -> int:
    s = Settings()
    c = build_container(s)
    try:
        # ---- LLM providers ----
        providers = {id(p): p for p in c.intent_llm.providers + c.relevance_llm.providers}.values()
        if not providers:
            record("LLM providers", False, False, "none configured – deterministic mode only")
        for p in providers:
            ok, detail = await p.preflight()
            record(f"LLM {p.name} model lookup", False, ok, detail)
            t = time.perf_counter()
            try:
                res = await p.complete_json('Return {"ok": true} as JSON.', "ping", 20)
                good = res.data.get("ok") is True
                record(f"LLM {p.name} JSON completion", True, good,
                       f"model={res.model} {time.perf_counter() - t:.1f}s in={res.input_tokens} "
                       f"out={res.output_tokens} data={res.data}")
            except UpstreamError as e:
                record(f"LLM {p.name} JSON completion", True, False, f"{e} {e.body[:200]}")
            except Exception as e:  # noqa: BLE001
                record(f"LLM {p.name} JSON completion", True, False, f"{e.__class__.__name__}: {e}")

        # ---- search ----
        sp = c.discovery.search.provider
        if sp is None:
            record("Search provider", True, False, "not configured – set SERPER_API_KEY")
        else:
            try:
                rows = await sp.search('site:linkedin.com/in "startup founder" "London"', "gb", 10)
                record(f"Search {sp.name} site: query", True, bool(rows),
                       f"{len(rows)} results; first={rows[0].link if rows else '-'}")
            except UpstreamError as e:
                record(f"Search {sp.name} site: query", True, False, f"{e} {e.body[:200]}")

        # ---- YouTube ----
        if s.youtube_api_key:
            try:
                d = await request_json(c.client, "GET", "https://www.googleapis.com/youtube/v3/search",
                                       params={"part": "snippet", "type": "channel", "q": "cricket Ahmedabad",
                                               "maxResults": 3, "regionCode": "IN"},
                                       headers={"x-goog-api-key": s.youtube_api_key})
                record("YouTube Data API channel search", False, "items" in d, f"{len(d.get('items', []))} items")
            except UpstreamError as e:
                record("YouTube Data API channel search", False, False, f"{e} {e.body[:200]}")
        else:
            record("YouTube Data API", False, True, "not configured – Google site: search used instead")

        # ---- website fetch path ----
        url = "https://www.python.org/"
        try:
            allowed = await is_allowed(c.client, TTLCache(), url, "ProspectDiscoveryBot/1.0")
            ua = {"User-Agent": "ProspectDiscoveryBot/1.0"}
            page = await safe_get(c.client, url, headers=ua) if allowed else None
            record("Website fetch (robots + SSRF-safe GET)", False, bool(page),
                   f"robots_allowed={allowed} bytes={len(page[1]) if page else 0}")
        except Exception as e:  # noqa: BLE001
            record("Website fetch (robots + SSRF-safe GET)", False, False, f"{e.__class__.__name__}: {e}")
    finally:
        await c.aclose()

    required_failed = [r for r in RESULTS if r[1] and not r[2]]
    print(f"\n{len(required_failed)} required check(s) failed." if required_failed else "\nAll required checks passed.")
    return 1 if required_failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

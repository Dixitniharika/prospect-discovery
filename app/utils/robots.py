"""robots.txt compliance (RFC 9309) for the only direct page fetches we make: prospects' own websites.

* 200      -> parse and obey rules for our user-agent
* 4xx      -> no restrictions (RFC 9309 §2.3.1.3)
* 5xx/err  -> assume complete disallow (RFC 9309 §2.3.1.4)
Results are cached per origin.
"""
import logging
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from app.utils.cache import TTLCache
from app.utils.safe_fetch import BlockedURL, safe_fetch

log = logging.getLogger(__name__)

ROBOTS_AGENT = "ProspectDiscoveryBot"


async def _load(client: httpx.AsyncClient, origin: str, ua: str) -> list[str] | str:
    try:
        res = await safe_fetch(client, origin + "/robots.txt", headers={"User-Agent": ua}, max_bytes=200_000,
                               total_timeout=6, allowed_types=("text/plain", "text/html", "application/octet"))
    except (BlockedURL, httpx.HTTPError, TimeoutError, ValueError, UnicodeError):
        return "disallow"
    if res is None or res.status >= 500:
        return "disallow"
    if res.status != 200:
        return "allow"
    return res.text.splitlines()


async def is_allowed(client: httpx.AsyncClient, cache: TTLCache, url: str, ua: str) -> bool:
    p = urlparse(url)
    origin = f"{p.scheme}://{p.netloc}"

    async def _get():
        return await _load(client, origin, ua)

    rules = await cache.get_or_set(cache.key("robots", origin), _get)
    if rules == "allow":
        return True
    if rules == "disallow":
        return False
    rp = RobotFileParser()
    rp.parse(rules)
    ok = rp.can_fetch(ROBOTS_AGENT, url)
    if not ok:
        log.info("robots.txt disallows %s", url)
    return ok

"""SSRF-safe, size-bounded HTTP GET for fetching untrusted third-party websites.

* only http/https on ports 80/443
* every hop (incl. redirects, followed manually) must resolve exclusively to public IPs
* body is streamed and cut at `max_bytes` (no unbounded memory use)
"""
import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import httpx

MAX_REDIRECTS = 3


class BlockedURL(Exception):
    pass


def _ip_is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not (addr.is_multicast or addr.is_reserved)


async def assert_public_url(url: str) -> None:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise BlockedURL("scheme")
    if p.username or p.password:
        raise BlockedURL("credentials in url")
    port = p.port or (443 if p.scheme == "https" else 80)
    if port not in (80, 443):
        raise BlockedURL("port")
    host = p.hostname
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise BlockedURL("dns") from e
    ips = {i[4][0] for i in infos}
    if not ips or not all(_ip_is_public(ip) for ip in ips):
        raise BlockedURL("non-public address")


@dataclass
class FetchResult:
    status: int
    url: str
    content_type: str
    text: str


async def safe_fetch(client: httpx.AsyncClient, url: str, *, headers: dict, max_bytes: int = 600_000,
                     timeout: float = 8.0, total_timeout: float = 15.0,  # noqa: ASYNC109
                     allowed_types: tuple[str, ...] = ("text/html",)) -> FetchResult | None:
    """SSRF-safe GET. Returns the final status for every response (body only for allowed content types).
    `total_timeout` bounds the whole exchange, so a slow-drip server cannot hold a worker for long."""
    async def _run() -> FetchResult | None:
        cur = url
        for _ in range(MAX_REDIRECTS + 1):
            await assert_public_url(cur)
            async with client.stream("GET", cur, headers=headers, follow_redirects=False, timeout=timeout) as r:
                if r.is_redirect:
                    loc = r.headers.get("location")
                    if not loc:
                        return None
                    cur = urljoin(cur, loc)
                    continue
                ctype = r.headers.get("content-type", "").lower()
                if r.status_code != 200 or not any(t in ctype for t in allowed_types):
                    return FetchResult(r.status_code, str(r.url), ctype, "")
                buf = bytearray()
                async for chunk in r.aiter_bytes():
                    buf += chunk
                    if len(buf) >= max_bytes:
                        break
                return FetchResult(200, str(r.url), ctype,
                                   bytes(buf[:max_bytes]).decode(r.encoding or "utf-8", errors="replace"))
        return None

    return await asyncio.wait_for(_run(), timeout=total_timeout)


async def safe_get(client: httpx.AsyncClient, url: str, *, headers: dict, max_bytes: int = 600_000,
                   timeout: float = 8.0) -> tuple[str, str] | None:  # noqa: ASYNC109
    """Return (final_url, html) for a 200 HTML page, else None. Raises BlockedURL for unsafe targets."""
    res = await safe_fetch(client, url, headers=headers, max_bytes=max_bytes, timeout=timeout)
    if res is None or res.status != 200 or not res.text:
        return None
    return res.url, res.text

"""Turns raw search results / pages into RawProfile objects with validated contact data."""
import asyncio
import logging
import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.schemas import QueryIntent, RawProfile
from app.services.http import USER_AGENT
from app.services.search_service import SearchResult
from app.utils.cache import TTLCache
from app.utils.normalizers import detect_platform, name_from_title, normalize_url
from app.utils.robots import is_allowed
from app.utils.safe_fetch import BlockedURL, safe_get
from app.utils.validators import (
    clean_email,
    extract_emails,
    extract_phones,
    extract_whatsapp,
    normalize_whatsapp,
    region_for_country,
    whatsapp_from_phone,
)

log = logging.getLogger(__name__)

_WA_LABEL = re.compile(r"whats\s?app[^0-9+]{0,15}((?:\+|00)?\d[\d\s().\-]{7,}\d)", re.I)


def location_hint(text: str, intent: QueryIntent) -> str | None:
    t = text.lower()
    hits = [x for x in intent.location.terms() + intent.location_aliases if x and x.lower() in t]
    return intent.location.label() if hits else None


def contacts_from_text(text: str, intent: QueryIntent) -> tuple[list[str], list[str], list[str]]:
    region = region_for_country(intent.location.country)
    emails = extract_emails(text)
    phones = extract_phones(text, region)
    wa = extract_whatsapp(text)
    for m in _WA_LABEL.findall(text or ""):  # number explicitly labelled as WhatsApp
        p = extract_phones(m, region)
        if p:
            link = whatsapp_from_phone(p[0])
            if link not in wa:
                wa.append(link)
    return emails, phones, wa


def profile_from_result(r: SearchResult, intent: QueryIntent, via: str,
                        expected_platform: str | None = None) -> RawProfile | None:
    platform, handle = detect_platform(r.link)
    if expected_platform and platform != expected_platform:
        return None
    if platform is None or handle is None:
        return None
    text = f"{r.title} {r.snippet}"
    emails, phones, wa = contacts_from_text(r.snippet, intent)
    name = name_from_title(r.title)
    if platform == "WhatsApp":
        name = name if name and "whatsapp" not in name.lower() else None
    return RawProfile(
        platform=platform, url=normalize_url(r.link), name=name, handle=handle, title=r.title,
        snippet=r.snippet, location_hint=location_hint(text, intent), source_url=r.link,
        discovered_via=f"{via}:{r.query}", emails=emails, phones=phones, whatsapp=wa,
    )


@dataclass
class PageSnapshot:
    """Intent-independent facts extracted from one public page (cacheable across requests)."""
    final_url: str
    text: str
    mailtos: list[str]
    tels: list[str]
    hrefs: list[str]
    description: str
    site_name: str = ""


def _snapshot(final_url: str, html: str) -> PageSnapshot:
    soup = BeautifulSoup(html, "html.parser")
    for s in soup(["script", "style", "noscript"]):
        s.decompose()
    desc = soup.find("meta", attrs={"name": "description"})
    og = soup.find("meta", attrs={"property": "og:site_name"})
    return PageSnapshot(
        final_url=final_url,
        text=soup.get_text(" ", strip=True)[:50_000],
        mailtos=[a["href"][7:].split("?")[0] for a in soup.select('a[href^="mailto:"]')][:20],
        tels=[a["href"][4:] for a in soup.select('a[href^="tel:"]')][:20],
        hrefs=[urljoin(final_url, a["href"]) for a in soup.find_all("a", href=True)][:500],
        description=(desc.get("content") or "")[:400] if desc else "",
        site_name=(og.get("content") or "").strip()[:80] if og else "",
    )


def _same_site(email: str, host: str) -> bool:
    domain = email.rsplit("@", 1)[-1]
    return domain == host or domain.endswith("." + host) or host.endswith("." + domain)


async def fetch_snapshot(client: httpx.AsyncClient, cache: TTLCache, url: str) -> PageSnapshot | None:
    if not await is_allowed(client, cache, url, USER_AGENT):
        return None

    async def _get():
        try:
            res = await safe_get(client, url, headers={"User-Agent": USER_AGENT})
        except BlockedURL as e:
            log.warning("blocked fetch of %s (%s)", url, e)
            return None
        except (httpx.HTTPError, TimeoutError, ValueError, UnicodeError):
            return None
        return _snapshot(*res) if res else None

    return await cache.get_or_set(cache.key("page", url), _get)


async def enrich_from_website(client: httpx.AsyncClient, cache: TTLCache, prof: RawProfile,
                              intent: QueryIntent) -> None:
    """Fetch a prospect's own public website (robots.txt obeyed, SSRF-safe, no auth) and attach
    published contacts + the social profiles the site itself links to."""
    snap = await fetch_snapshot(client, cache, prof.url)
    if snap is None:
        return
    region = region_for_country(intent.location.country)
    host = urlparse(snap.final_url).hostname or ""
    host = host[4:] if host.startswith("www.") else host

    # Emails: explicit mailto links are deliberate publications; addresses merely appearing in page text are
    # only accepted on the site's own domain (avoids web-agency / platform / third-party addresses).
    mailto_emails = [e for e in (clean_email(m) for m in snap.mailtos) if e]
    text_emails = [e for e in extract_emails(snap.text) if _same_site(e, host)]
    own_first = sorted(dict.fromkeys(mailto_emails + text_emails), key=lambda e: not _same_site(e, host))
    prof.emails = list(dict.fromkeys(prof.emails + own_first[:2]))

    phones = [p for t in snap.tels for p in extract_phones(t, region)] or extract_phones(snap.text[:20_000], region)
    prof.phones = list(dict.fromkeys(prof.phones + phones[:2]))

    wa, links = [], set()
    for href in snap.hrefs:
        plat, handle = detect_platform(href)
        if plat == "WhatsApp":
            n = normalize_whatsapp(href)
            if n:
                wa.append(n)
        elif plat and handle:
            links.add(normalize_url(href))
    _, _, text_wa = contacts_from_text(snap.text[:20_000], intent)
    prof.whatsapp = list(dict.fromkeys(prof.whatsapp + wa + text_wa))[:2]
    prof.linked_urls = sorted(links)[:12]
    if not prof.location_hint:
        prof.location_hint = location_hint(snap.description + " " + snap.text[:5000], intent)
    if snap.site_name and prof.platform == "Website":
        prof.name = snap.site_name  # the site's own declared name beats a search-result page title
    if snap.description and len(prof.snippet) < 80:
        prof.snippet = (prof.snippet + " " + snap.description)[:500]


async def enrich_many(client: httpx.AsyncClient, cache: TTLCache, profiles: list[RawProfile],
                      intent: QueryIntent, limit: int, deadline: float) -> None:
    """Best-effort, bounded enrichment: max `limit` sites, 4 in parallel, whole stage capped at `deadline`s.
    Profiles not enriched in time are simply returned as discovered."""
    sem = asyncio.Semaphore(4)

    async def one(p):
        async with sem:
            await enrich_from_website(client, cache, p, intent)

    tasks = [asyncio.create_task(one(p)) for p in profiles[:limit]]
    if not tasks:
        return
    done, pending = await asyncio.wait(tasks, timeout=deadline)
    for t in pending:
        t.cancel()
    for t in done:
        if t.exception():
            log.warning("enrichment failed: %s", t.exception().__class__.__name__)

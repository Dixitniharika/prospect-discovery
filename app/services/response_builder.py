"""Maps consolidated internal profile groups to the public response contract (Output Rules §5)."""
from app.schemas import Prospect, RawProfile, SocialLink
from app.utils.normalizers import detect_platform, normalize_url

# Internal -> assessment platform names. Websites are discovered through Google.
PLATFORM_LABEL = {"Website": "Google"}
LINK_ORDER = ["LinkedIn", "Facebook", "Instagram", "X", "YouTube", "Threads", "Google", "Email", "Phone",
              "WhatsApp"]
SAFE_SCHEMES = ("https://", "http://", "mailto:", "tel:")


def build_links(group: list[RawProfile], claimed: frozenset[str] = frozenset()) -> list[SocialLink]:
    """`claimed` = URLs that belong to *other* prospects; a site's outbound link to such a profile is not
    attributed to this prospect (prevents the same profile appearing under two prospects)."""
    seen, links = set(), []

    def add(platform: str, link: str):
        if not link.lower().startswith(SAFE_SCHEMES):  # final allow-list: never emit javascript:, data:, ...
            return
        key = (platform, link.lower())
        if key not in seen:
            seen.add(key)
            links.append(SocialLink(platform=platform, link=link))

    for p in group:
        add(PLATFORM_LABEL.get(p.platform, p.platform), p.url)
        for u in p.linked_urls:  # self-published links found on the prospect's own site
            plat, handle = detect_platform(u)
            if plat and handle and normalize_url(u) not in claimed:
                add(plat, normalize_url(u))
    for p in group:
        for e in p.emails:
            add("Email", f"mailto:{e}")
        for ph in p.phones:
            add("Phone", f"tel:{ph}")
        for w in p.whatsapp:
            add("WhatsApp", w)
    links.sort(key=lambda l: LINK_ORDER.index(l.platform) if l.platform in LINK_ORDER else 99)
    return links


def build_prospect(name: str, group: list[RawProfile], score: float, evidence: list[str],
                   verification: str, claimed: frozenset[str] = frozenset()) -> Prospect:
    return Prospect(
        name=name,
        location=next((p.location_hint for p in group if p.location_hint), None),
        social_link=build_links(group, claimed),
        relevance_score=round(score, 3),
        match_evidence=evidence,
        verification=verification,
        sources=list(dict.fromkeys(p.source_url for p in group))[:5],
    )

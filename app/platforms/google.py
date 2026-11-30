"""Google: general web discovery. Returns profile URLs of any supported platform and,
for business/individual websites, the site itself (later enriched with contacts & social links).
Generic list/directory/news pages are discarded – they are not prospects."""
import re
from urllib.parse import urlparse

from app.platforms.base import DiscoveryContext, Platform, loc_phrase, register
from app.schemas import RawProfile
from app.services.profile_extractor import contacts_from_text, location_hint, profile_from_result
from app.utils.normalizers import is_social_host, name_from_title, normalize_url

_LISTICLE = re.compile(r"\b(top|best|\d+\s+(best|top)|list of|directory|near me|reviews?|ranking|news|"
                       r"how to|what is|guide|jobs?|wikipedia)\b", re.I)
_NON_PROSPECT_HOSTS = re.compile(
    r"(clutch\.co|yelp|tripadvisor|zomato|justdial|glassdoor|indeed|crunchbase|reddit|quora|medium\.com|"
    r"wikipedia|eventbrite|meetup|upwork|fiverr|designrush|goodfirms|sortlist|tiktok|pinterest|"
    r"\.gov|news|times|post\.com|bbc|cnn|espn|forbes|bloomberg)", re.I)


@register
class GooglePlatform(Platform):
    name = "Google"

    async def discover(self, ctx: DiscoveryContext) -> list[RawProfile]:
        i = ctx.intent
        queries = (i.search_queries or [f"{i.audience} {loc_phrase(i)}"])[:2]
        queries.append(f'{i.audience} {loc_phrase(i)} "contact" email')
        out: dict[str, RawProfile] = {}
        for q in queries:
            for r in await ctx.search.search(q, i.location.country):
                p = profile_from_result(r, i, ctx.via)
                if p:
                    out.setdefault(p.url, p)
                    continue
                if is_social_host(r.link) or _NON_PROSPECT_HOSTS.search(r.link) or _LISTICLE.search(r.title):
                    continue
                path = urlparse(r.link).path.strip("/")
                if path.count("/") > 1:  # deep article pages are rarely a prospect's home
                    continue
                name = name_from_title(r.title)
                if not name:
                    continue
                emails, phones, wa = contacts_from_text(r.snippet, i)
                home = normalize_url(f"{urlparse(r.link).scheme}://{urlparse(r.link).netloc}")
                out.setdefault(home, RawProfile(
                    platform="Website", url=home, name=name, title=r.title, snippet=r.snippet,
                    location_hint=location_hint(r.title + " " + r.snippet, i), source_url=r.link,
                    discovered_via=f"{ctx.via}:{q}", emails=emails, phones=phones,
                    whatsapp=wa))
        return list(out.values())

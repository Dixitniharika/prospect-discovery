"""Email: finds publicly *published* addresses that appear in indexed bios/pages
(never guessed from name patterns)."""
from app.platforms.base import DiscoveryContext, Platform, loc_phrase, register
from app.schemas import RawProfile
from app.services.profile_extractor import contacts_from_text, location_hint
from app.utils.normalizers import detect_platform, is_social_host, name_from_title, normalize_url


@register
class EmailPlatform(Platform):
    name = "Email"

    async def discover(self, ctx: DiscoveryContext) -> list[RawProfile]:
        i = ctx.intent
        q = f'{i.audience} {loc_phrase(i)} ("@gmail.com" OR "email" OR "contact us")'
        out = []
        for r in await ctx.search.search(q, i.location.country):
            emails, phones, wa = contacts_from_text(r.snippet, i)
            if not emails:
                continue
            name = name_from_title(r.title)
            if not name:
                continue
            plat, handle = detect_platform(r.link)
            if plat and not handle:
                continue
            if not plat and is_social_host(r.link):
                continue
            out.append(RawProfile(
                platform=plat or "Website", url=normalize_url(r.link), name=name, handle=handle,
                title=r.title, snippet=r.snippet, location_hint=location_hint(r.title + r.snippet, i),
                source_url=r.link, discovered_via=f"{ctx.via}:{q}",
                emails=emails, phones=phones, whatsapp=wa))
        return out

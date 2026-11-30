"""WhatsApp has no public user search. We discover *publicly published* WhatsApp click-to-chat
links (wa.me / api.whatsapp.com) via Google and attach those found on prospects' own pages/bios."""
from app.platforms.base import DiscoveryContext, Platform, loc_phrase, register
from app.schemas import RawProfile
from app.services.profile_extractor import contacts_from_text, location_hint
from app.utils.normalizers import detect_platform, name_from_title


@register
class WhatsAppPlatform(Platform):
    name = "WhatsApp"

    async def discover(self, ctx: DiscoveryContext) -> list[RawProfile]:
        i = ctx.intent
        q = f'{i.audience} {loc_phrase(i)} "wa.me" OR "whatsapp"'
        out = []
        for r in await ctx.search.search(q, i.location.country):
            emails, phones, wa = contacts_from_text(f"{r.snippet} {r.link}", i)
            if not wa:
                continue
            plat, handle = detect_platform(r.link)
            name = name_from_title(r.title)
            if not name or plat == "WhatsApp":
                continue
            out.append(RawProfile(
                platform=plat if (plat and handle) else "Website", url=r.link, name=name, handle=handle,
                title=r.title, snippet=r.snippet, location_hint=location_hint(r.title + r.snippet, i),
                source_url=r.link, discovered_via=f"{ctx.via}:{q}",
                emails=emails, phones=phones, whatsapp=wa))
        return out

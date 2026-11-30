"""YouTube: official YouTube Data API v3 (channel search) when a key is present,
otherwise Google `site:youtube.com` discovery."""
from app.platforms.base import DiscoveryContext, SiteSearchPlatform, register
from app.schemas import RawProfile
from app.services.http import request_json
from app.services.profile_extractor import contacts_from_text, location_hint
from app.utils.validators import region_for_country


@register
class YouTubePlatform(SiteSearchPlatform):
    name = "YouTube"
    site = "youtube.com"
    profile_hint = "-inurl:watch -inurl:shorts"

    def is_available(self, ctx):
        if ctx.settings.youtube_api_key:
            return True, None
        return super().is_available(ctx)

    async def discover(self, ctx: DiscoveryContext) -> list[RawProfile]:
        if not ctx.settings.youtube_api_key:
            return await super().discover(ctx)
        intent = ctx.intent
        q = f"{intent.interest} {intent.location.city or ''}".strip()
        params = {"part": "snippet", "type": "channel", "q": q, "maxResults": ctx.settings.results_per_platform}
        rc = region_for_country(intent.location.country)
        if rc:
            params["regionCode"] = rc

        async def _do():
            return await request_json(ctx.client, "GET", "https://www.googleapis.com/youtube/v3/search",
                                      params=params, headers={"x-goog-api-key": ctx.settings.youtube_api_key})

        data = await ctx.cache.get_or_set(ctx.cache.key("yt", params), _do)
        out = []
        for it in data.get("items", []):
            sn = it["snippet"]
            cid = it["id"]["channelId"]
            text = f"{sn.get('channelTitle', '')} {sn.get('description', '')}"
            emails, phones, wa = contacts_from_text(sn.get("description", ""), intent)
            out.append(RawProfile(
                platform="YouTube", url=f"https://youtube.com/channel/{cid}", name=sn.get("channelTitle"),
                handle=cid, title=sn.get("channelTitle", ""), snippet=sn.get("description", ""),
                location_hint=location_hint(text, intent), source_url=f"https://youtube.com/channel/{cid}",
                discovered_via="youtube_data_api", emails=emails, phones=phones, whatsapp=wa))
        return out

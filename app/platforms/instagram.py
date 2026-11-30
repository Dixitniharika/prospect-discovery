from app.platforms.base import SiteSearchPlatform, register


@register
class InstagramPlatform(SiteSearchPlatform):
    name = "Instagram"
    site = "instagram.com"
    # a bare "-inurl:p" is too broad for Google tokenisation; /p/ posts are filtered by the URL pattern instead
    profile_hint = "-inurl:reel"

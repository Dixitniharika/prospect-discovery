from app.platforms.base import SiteSearchPlatform, register


@register
class XPlatform(SiteSearchPlatform):
    name = "X"
    site = "x.com"
    profile_hint = "-inurl:status"

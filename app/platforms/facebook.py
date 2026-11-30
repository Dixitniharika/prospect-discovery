from app.platforms.base import SiteSearchPlatform, register


@register
class FacebookPlatform(SiteSearchPlatform):
    name = "Facebook"
    site = "facebook.com"
    profile_hint = "-inurl:groups -inurl:posts -inurl:events"

from app.platforms.base import SiteSearchPlatform, register


@register
class ThreadsPlatform(SiteSearchPlatform):
    name = "Threads"
    profile_hint = "-inurl:post"
    max_queries = 2

    def sites(self, intent):
        return ["threads.net", "threads.com"]  # Google indexes profiles under both domains

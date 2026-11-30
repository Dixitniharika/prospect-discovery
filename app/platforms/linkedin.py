from app.platforms.base import SiteSearchPlatform, register
from app.schemas import QueryIntent


@register
class LinkedInPlatform(SiteSearchPlatform):
    name = "LinkedIn"

    def sites(self, intent: QueryIntent) -> list[str]:
        # business audiences: company pages first, then people (owners/founders)
        if intent.target_type == "business":
            return ["linkedin.com/company", "linkedin.com/in"]
        return ["linkedin.com/in"]

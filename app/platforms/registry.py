"""Platform registry. Importing a module registers its platform via `@register`."""
from app.platforms import email, facebook, google, instagram, linkedin, threads, whatsapp, x_platform, youtube  # noqa: F401
from app.platforms.base import PLATFORM_REGISTRY, Platform

DEFAULT_ORDER = ["Google", "LinkedIn", "X", "YouTube", "Instagram", "WhatsApp", "Facebook", "Email", "Threads"]


def enabled_platforms(enabled: str = "") -> list[Platform]:
    """`enabled` is a comma-separated allow-list (case-insensitive); empty = all registered platforms."""
    wanted = {e.strip().lower() for e in enabled.split(",") if e.strip()}
    names = DEFAULT_ORDER + sorted(set(PLATFORM_REGISTRY) - set(DEFAULT_ORDER))
    return [PLATFORM_REGISTRY[n]() for n in names
            if n in PLATFORM_REGISTRY and (not wanted or n.lower() in wanted)]

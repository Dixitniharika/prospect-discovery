"""URL / name normalisation and platform detection."""
import re
from urllib.parse import urlparse, urlunparse

# platform -> (host regex, path regex that identifies a *profile* (group 1 = handle))
# Negative look-aheads list reserved first path segments that are product pages, share widgets or tracking
# endpoints – commonly linked from websites and must never be mistaken for a person's profile.
PROFILE_PATTERNS: dict[str, tuple[str, str]] = {
    "LinkedIn": (r"^linkedin\.com$", r"^/(?:in|company)/([^/?#]+)/?$"),
    "X": (r"^x\.com$",
          r"^/(?!(?:i|home|search|explore|hashtag|intent|share|status|settings|messages|notifications|login|"
          r"signup|tos|privacy|compose|who_to_follow|about)(?:/|$))([a-z0-9_]{1,15})/?$"),
    "Instagram": (r"^instagram\.com$",
                  r"^/(?!(?:p|reel|reels|explore|stories|tv|accounts|about|developer|legal|direct|web)(?:/|$))"
                  r"([a-z0-9_.]{1,30})/?$"),
    "Facebook": (r"^facebook\.com$",
                 r"^/(?!(?:groups|events|watch|posts|photo|photos|story|sharer|share|dialog|plugins|hashtag|login|"
                 r"marketplace|reel|reels|videos|pages|help|policies|privacy|business|gaming|media|public|search|"
                 r"tr|l|ads|settings|legal|home)(?:[/.]|$))"
                 r"((?:people/[^/]+/\d+)|(?:profile\.php)|[A-Za-z0-9.\-]{3,}(?<!\.php))/?$"),
    "YouTube": (r"^youtube\.com$", r"^/((?:@[^/?#]+)|(?:channel/[^/?#]+)|(?:c/[^/?#]+)|(?:user/[^/?#]+))/?$"),
    "Threads": (r"^threads\.(net|com)$", r"^/(@[a-z0-9_.]{1,30})/?$"),
    # only click-to-chat links; group invites (chat.whatsapp.com) are not a person's contact
    "WhatsApp": (r"^(wa\.me|api\.whatsapp\.com)$", r"^/(.+)$"),
}

# Registrable domains of social networks / aggregators: results on these hosts are never "prospect websites".
SOCIAL_DOMAINS = frozenset({
    "linkedin.com", "twitter.com", "x.com", "instagram.com", "facebook.com", "fb.com", "youtube.com", "youtu.be",
    "threads.net", "threads.com", "whatsapp.com", "wa.me", "tiktok.com", "pinterest.com", "reddit.com",
    "google.com", "bing.com", "yelp.com", "tripadvisor.com", "wikipedia.org", "amazon.com", "apple.com",
    "medium.com", "quora.com",
})
_SOCIAL_SUBDOMAIN_PREFIXES = ("www.", "m.", "mobile.", "web.", "touch.", "business.")
_CASE_INSENSITIVE_HOSTS = {"linkedin.com", "x.com", "instagram.com", "threads.net", "threads.com", "facebook.com"}


def _base_host(host: str) -> str:
    """Host with port removed and a leading 'www.' stripped."""
    host = host.lower().split(":")[0].rstrip(".")
    return host[4:] if host.startswith("www.") else host


def _social_domain(host: str) -> str | None:
    for d in SOCIAL_DOMAINS:
        if host == d or host.endswith("." + d):
            return d
    return None


def normalize_url(url: str) -> str:
    """Canonical form used for identity/dedup. Only *social* hosts get aggressive canonicalisation
    (sub-domain / country-prefix stripping, case folding); arbitrary websites keep their host."""
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    p = urlparse(url)
    host = _base_host(p.netloc)
    path = p.path.rstrip("/") or "/"
    query = ""
    social = _social_domain(host)
    if social:
        if social != "whatsapp.com":  # api./chat.whatsapp.com are distinct services – keep them
            host = social  # uk.linkedin.com, m.facebook.com, mobile.twitter.com -> registrable domain
        if host == "twitter.com":
            host = "x.com"
        if host == "fb.com":
            host = "facebook.com"
        if host in _CASE_INSENSITIVE_HOSTS:
            path = path.lower()
        elif host == "youtube.com" and path.startswith("/@"):
            path = path.lower()  # @handles are case-insensitive; /channel/UC... ids are NOT
        if host == "facebook.com" and path == "/profile.php":
            ids = re.findall(r"(?:^|&)id=(\d+)", p.query)
            query = f"id={ids[0]}" if ids else ""
        elif host.endswith("whatsapp.com"):
            query = p.query
    return urlunparse(("https", host, path, "", query, ""))


def detect_platform(url: str) -> tuple[str | None, str | None]:
    """Return (platform, handle) if url is a *profile* URL on a known platform."""
    try:
        p = urlparse(normalize_url(url))
        host = p.netloc
    except ValueError:
        return None, None
    for platform, (host_re, path_re) in PROFILE_PATTERNS.items():
        if re.search(host_re, host, re.I):
            m = re.match(path_re, p.path if p.path != "/" else "", re.I)
            if m:
                handle = m.group(1)
                if platform == "Facebook" and handle == "profile.php":
                    if not p.query:
                        return platform, None
                    handle = p.query
                return platform, handle
            return platform, None  # known platform but not a profile URL
    return None, None


def is_social_host(url: str) -> bool:
    try:
        return _social_domain(_base_host(urlparse(url).netloc)) is not None
    except ValueError:
        return True


def normalize_handle(h: str | None) -> str | None:
    if not h:
        return None
    h = h.lower().lstrip("@")
    for pre in ("in/", "company/", "channel/", "c/", "user/"):
        if h.startswith(pre):
            h = h[len(pre):]
    h = re.sub(r"-[0-9a-f]{6,}$", "", h)  # linkedin suffix ids
    h = re.sub(r"[^a-z0-9]", "", h)
    return h or None


_TITLE_SPLIT = re.compile(r"\s+[|\-–—•·:]\s+|\s+\(@|\s+on\s+(Instagram|X|Twitter|Threads|Facebook)\b|\s+\(")
_JUNK_NAMES = {"instagram", "facebook", "linkedin", "youtube", "x", "twitter", "threads", "home", "login",
               "log in", "sign up", "profile", "page"}


def name_from_title(title: str) -> str | None:
    """Derive a display name from a search-result title like 'John Smith - Founder - Acme | LinkedIn'."""
    if not title:
        return None
    t = title.replace("\u200e", "").strip()
    first = _TITLE_SPLIT.split(t)[0].strip(" \"'")
    first = re.sub(r"\s*['’]s\s+(post|profile|video|reel).*$", "", first, flags=re.I)
    first = re.sub(r"^(welcome to|home\s*[-|:]|official (site|website) of)\s+", "", first, flags=re.I).strip()
    if not first or first.lower() in _JUNK_NAMES or len(first) > 80:
        return None
    if re.search(r"https?://|www\.", first):
        return None
    return first


def name_key(name: str | None) -> str:
    if not name:
        return ""
    n = name.lower()
    n = re.sub(r"\b(mr|mrs|ms|dr|official|the|ltd|llc|inc)\b\.?", " ", n)
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    return " ".join(n.split())

"""Section 3 – entity resolution across platforms (union-find over identity signals)."""
import re
from urllib.parse import urlparse

from rapidfuzz import fuzz

from app.schemas import RawProfile
from app.utils.normalizers import name_key, normalize_handle, normalize_url


class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def names_compatible(a: str | None, b: str | None, threshold: int = 88) -> bool:
    ka, kb = name_key(a), name_key(b)
    if not ka or not kb:
        return True  # unknown name doesn't contradict
    ta, tb = set(ka.split()), set(kb.split())
    return (fuzz.token_sort_ratio(ka, kb) >= threshold
            or ka.replace(" ", "") == kb.replace(" ", "")           # "acmedigital" vs "Acme Digital"
            or (min(len(ta), len(tb)) >= 2 and (ta <= tb or tb <= ta)))  # whole-token subset, never 1 token


def _site_matches_handle(site_url: str, handle: str | None) -> bool:
    """python.org linking to linkedin.com/company/python-software-foundation: the site's own brand label is a
    whole token of the linked handle – strong evidence the site is linking to *its own* profile."""
    if not handle:
        return False
    host = (urlparse(site_url).hostname or "").removeprefix("www.")
    label = host.split(".")[0] if host else ""
    tokens = set(re.split(r"[^a-z0-9]+", handle.lower())) | {re.sub(r"[^a-z0-9]", "", handle.lower())}
    return len(label) >= 4 and (label in tokens or re.sub(r"[^a-z0-9]", "", handle.lower()).startswith(label))


def consolidate(profiles: list[RawProfile]) -> list[list[RawProfile]]:
    """Merge rules (strongest first). Name similarity ALONE never merges two profiles.
    1. identical normalised URL
    2. one profile/website explicitly links to the other (self-published cross-link) AND names compatible
    3. shared published email / phone / WhatsApp link
    4. identical handle on two platforms (len>=5) AND compatible display names
    """
    n = len(profiles)
    dsu = _DSU(n)
    by_url: dict[str, int] = {}
    by_contact: dict[str, int] = {}
    by_handle: dict[str, list[int]] = {}

    for i, p in enumerate(profiles):
        u = normalize_url(p.url)
        if u in by_url:
            dsu.union(i, by_url[u])
        by_url.setdefault(u, i)

    for i, p in enumerate(profiles):
        for lu in p.linked_urls:
            j = by_url.get(normalize_url(lu))
            # a site can link to *other* entities (clients, partners, its web agency) – only merge when the
            # display names are compatible, so a link alone never fuses two different businesses/people
            if j is not None and (names_compatible(p.name, profiles[j].name, 60)
                                  or _site_matches_handle(p.url, profiles[j].handle)):
                dsu.union(i, j)
        for c in p.emails + p.phones + p.whatsapp:
            if c in by_contact:
                dsu.union(i, by_contact[c])
            by_contact.setdefault(c, i)
        h = normalize_handle(p.handle)
        if h and len(h) >= 5:
            by_handle.setdefault(h, []).append(i)

    for idxs in by_handle.values():
        for a in idxs:
            for b in idxs:
                if a < b and profiles[a].platform != profiles[b].platform and \
                        names_compatible(profiles[a].name, profiles[b].name, 70):
                    dsu.union(a, b)

    groups: dict[int, list[RawProfile]] = {}
    for i, p in enumerate(profiles):
        groups.setdefault(dsu.find(i), []).append(p)
    return list(groups.values())


_NAME_PRIORITY = {"LinkedIn": 0, "Facebook": 1, "YouTube": 2, "Website": 3, "X": 4, "Instagram": 5,
                  "Threads": 6}


def best_name(group: list[RawProfile]) -> str | None:
    cands = sorted((p for p in group if p.name), key=lambda p: (_NAME_PRIORITY.get(p.platform, 9), -len(p.name)))
    return cands[0].name if cands else None

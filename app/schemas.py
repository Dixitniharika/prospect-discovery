from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

PlatformName = Literal[
    "Google", "LinkedIn", "X", "YouTube", "Instagram",
    "WhatsApp", "Facebook", "Email", "Phone", "Threads", "Website",
]


# ---------- Request ----------
class DiscoveryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=300,
                       examples=["Football lovers in Washington DC in USA"])

    @field_validator("query")
    @classmethod
    def strip_and_check(cls, v: str) -> str:
        v = " ".join(v.split())
        if sum(c.isalpha() for c in v) < 3:
            raise ValueError("query must contain meaningful text")
        return v


# ---------- Query understanding ----------
class Location(BaseModel):
    city: str | None = None
    state: str | None = None
    country: str | None = None

    def label(self) -> str:
        return ", ".join(p for p in [self.city, self.country] if p)

    def terms(self) -> list[str]:
        return [p for p in [self.city, self.state, self.country] if p]


class QueryIntent(BaseModel):
    interest: str
    audience: str
    location: Location = Location()
    target_type: Literal["individual", "business", "any"] = "individual"
    keywords: list[str] = []          # synonyms / related terms used for relevance
    location_aliases: list[str] = []  # e.g. "DC", "D.C.", "DMV"
    search_queries: list[str] = []    # generic search phrases (no site: operator)
    source: Literal["llm", "heuristic"] = "heuristic"


# ---------- Internal discovery model ----------
class RawProfile(BaseModel):
    """One profile found on one platform (internal, keeps provenance)."""
    platform: str
    url: str
    name: str | None = None
    handle: str | None = None
    title: str = ""
    snippet: str = ""
    location_hint: str | None = None
    source_url: str  # where we discovered it (search result / API)
    discovered_via: str  # e.g. "serper", "youtube_api"
    emails: list[str] = []
    phones: list[str] = []
    whatsapp: list[str] = []
    linked_urls: list[str] = []  # other social URLs seen alongside this profile


# ---------- Response ----------
OutputPlatform = Literal["Google", "LinkedIn", "X", "YouTube", "Instagram", "WhatsApp", "Facebook", "Email",
                         "Threads", "Phone"]


class SocialLink(BaseModel):
    platform: OutputPlatform  # contract: only assessment platform names (+ Phone) can ever be emitted
    link: str = Field(..., pattern=r"^(https?://|mailto:|tel:)")


class Prospect(BaseModel):
    name: str = Field(..., min_length=1)
    location: str | None = None
    social_link: list[SocialLink] = []
    relevance_score: float = Field(0, ge=0, le=1)
    match_evidence: list[str] = []
    verification: Literal["verified", "inferred"] = "inferred"
    sources: list[str] = []


class PlatformStatus(BaseModel):
    platform: str
    status: Literal["ok", "error", "skipped"]
    results: int = 0
    detail: str | None = None


class ResponseMeta(BaseModel):
    """Measured (not estimated) per-request cost & latency figures."""
    request_id: str
    latency_ms: int
    stages_ms: dict[str, int] = {}
    search_calls: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    llm_models: list[str] = []
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cost_usd: float = 0.0
    raw_profiles: int = 0
    degraded: list[str] = []


class DiscoveryResponse(BaseModel):
    success: bool
    query: str
    total_prospects: int
    understanding: QueryIntent | None = None
    prospects: list[Prospect] = []
    platforms: list[PlatformStatus] = []
    meta: ResponseMeta | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _consistent(self):
        if self.total_prospects != len(self.prospects):
            raise ValueError("total_prospects must equal len(prospects)")
        return self

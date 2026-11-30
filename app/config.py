from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration (12-factor: environment / .env only)."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---- LLM ----
    llm_provider: str = "anthropic"              # primary: anthropic | openai | gemini | none
    llm_fallback_providers: str = "openai,gemini"  # tried in order; providers without a key are skipped
    relevance_model: str = ""                    # optional cheaper model (same vendor as primary) for step 2
    openai_api_key: str = ""
    # comma-separated candidates, tried in order; a retired/unavailable model is skipped automatically
    openai_model: str = "gpt-4o-mini,gpt-4.1-mini,gpt-5.4-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite,gemini-3.5-flash"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-5-5,claude-haiku-4-5"

    # ---- Search / platform APIs ----
    search_provider: Literal["serper", "google_cse"] = "serper"
    serper_api_key: str = ""
    google_cse_api_key: str = ""
    google_cse_cx: str = ""
    youtube_api_key: str = ""
    enabled_platforms: str = ""                  # comma-separated allow-list; empty = all

    # ---- Pipeline tuning ----
    results_per_platform: int = Field(10, ge=1, le=20)
    http_timeout_seconds: float = Field(12.0, gt=0, le=60)
    platform_timeout_seconds: float = Field(35.0, gt=0, le=120)
    fetch_websites_for_contacts: bool = True
    max_website_fetches: int = Field(8, ge=0, le=30)
    enrich_timeout_seconds: float = Field(15.0, gt=0, le=60)
    llm_timeout_seconds: float = Field(20.0, gt=0, le=120)  # per provider attempt, incl. retries
    request_budget_seconds: float = Field(75.0, gt=0, le=300)  # optional stages are skipped past this budget
    cache_ttl_seconds: int = Field(3600, ge=0)
    min_relevance_score: float = Field(0.4, ge=0, le=1)
    llm_relevance_check: bool = True
    max_llm_candidates: int = Field(30, ge=1, le=60)

    startup_preflight: bool = True       # token-free LLM key/model check at startup (logged, /health/ready)

    # ---- Outbound TLS ----
    use_system_trust_store: bool = True  # OS trust store (needed behind TLS-inspecting proxies, e.g. Zscaler)
    ca_bundle: str = ""                  # optional extra PEM bundle

    # ---- Abuse / cost protection ----
    api_keys: str = ""                 # comma-separated; empty = endpoint open (rate limit still applies)
    rate_limit_per_minute: int = 5     # per client
    rate_limit_per_day: int = 100      # per client
    max_concurrent_discoveries: int = 4

    @field_validator("llm_provider", "llm_fallback_providers", "search_provider", mode="before")
    @classmethod
    def _lower(cls, v: str) -> str:
        return (v or "").lower()

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def llm_chain(self) -> list[str]:
        chain = [self.llm_provider] + [p.strip() for p in self.llm_fallback_providers.split(",")]
        return [p for p in dict.fromkeys(chain) if p and p != "none"]


@lru_cache
def get_settings() -> Settings:
    return Settings()

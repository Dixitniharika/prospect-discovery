# AI-Powered Multi-Platform Prospect Discovery API

FastAPI service that turns a natural-language request such as *"Football lovers in Washington DC in USA"* into a
de-duplicated, evidence-scored list of **real public prospects** with their social profiles and publicly
published contact details.

```
POST http://localhost:4000/prospect-discovery
{"query": "Football lovers in Washington DC in USA"}
```

---

## 1. Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add SERPER_API_KEY and one of ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY
python scripts/check_providers.py   # live check of every external call with your keys (exit 0 = ready)
uvicorn app.main:app --host 0.0.0.0 --port 4000
# docs: http://localhost:4000/docs
pip install -r requirements-dev.txt && pytest -q   # offline tests
```

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` / `LLM_FALLBACK_PROVIDERS` | primary + ordered fallbacks: `openai` \| `gemini` \| `anthropic` \| `none` |
| `OPENAI_*`, `GEMINI_*`, `ANTHROPIC_*` | keys + ordered model candidates (defaults `claude-haiku-5-5,claude-haiku-4-5`; `gpt-4o-mini,gpt-4.1-mini,gpt-5.4-mini`; `gemini-3.5-flash-lite,gemini-3.5-flash`) |
| `RELEVANCE_MODEL` | optional cheaper model for the relevance step (e.g. `gpt-4.1-nano`) |
| `SEARCH_PROVIDER` | `serper` (Google SERP API, **recommended**) \| `google_cse` (Google Custom Search JSON API – *closed to new customers; discontinued 1 Jan 2027*, existing customers only) |
| `USE_SYSTEM_TRUST_STORE`, `CA_BUNDLE` | outbound TLS trust (OS store works behind TLS-inspecting proxies such as Zscaler) |
| `YOUTUBE_API_KEY` | optional – enables the official YouTube Data API v3 for channel discovery |
| `ENABLED_PLATFORMS` | comma-separated allow-list, empty = all 9 |
| `API_KEYS`, `RATE_LIMIT_*`, `MAX_CONCURRENT_DISCOVERIES` | abuse / cost protection |
| `LOG_JSON` | `true` = one JSON object per log line (with `request_id`) |
| others | tuning, see `.env.example` |

**Minimum to get real results:** one search key (`SERPER_API_KEY`). The LLM key is optional – without it a
deterministic parser and rule-based scoring are used (lower recall/precision).

### Produce the submission evidence (mandatory test queries)
```bash
uvicorn app.main:app --port 4000 &
python scripts/run_test_cases.py            # writes samples/*.json + samples/summary.md (measured metrics)
```

---

## 2. Architecture

Layered / hexagonal ("ports & adapters"): the API layer depends on services, services depend on **protocols**
(`LLMProvider`, `SearchProvider`, `Platform`), and concrete adapters are chosen in exactly one place – the
composition root `app/container.py`.

```
           HTTP ─▶ api/ (routes, deps: auth · rate-limit · load-shedding)      ◀─ main.py (app factory, middleware)
                        │ Depends(get_container)
                        ▼
              ProspectDiscoveryService  (services/prospect_service.py – pipeline of small stages)
   understand ─▶ discover (bulkheaded, parallel) ─▶ enrich ─▶ consolidate ─▶ score ─▶ verify ─▶ build response
      │               │                               │            │            │         │           │
QueryUnderstanding  platforms/* (@register)   profile_extractor  dedup    relevance   LLMService  response_builder
      │               │                        + utils/safe_fetch                      (fallback
  LLMService      SearchService (cache, metering)                                       chain)
      │               │
 providers/llm.py  providers/search.py      ◀── adapters: OpenAI · Gemini · Anthropic | Serper · Google CSE
```

```
app/
├── main.py                  app factory (create_app), middleware (request-id, size limit, headers), error envelope
├── container.py             composition root: builds & wires every dependency (overridable in tests)
├── config.py                typed, validated settings (pydantic-settings, 12-factor)
├── schemas.py               API contract + internal models; SocialLink.platform is a Literal of assessment names
├── api/
│   ├── routes.py            /prospect-discovery, /health
│   └── deps.py              container access, X-API-Key auth, rate limit, concurrency slot
├── providers/
│   ├── llm.py               LLMProvider protocol + OpenAI / Gemini / Anthropic adapters, price table
│   └── search.py            SearchProvider protocol + Serper / Google CSE adapters
├── services/
│   ├── prospect_service.py  pipeline orchestrator (stages, bulkheads, metrics)
│   ├── query_service.py     §1 QueryUnderstandingService (LLM → cached; deterministic fallback)
│   ├── llm_service.py       provider fallback chain + token / cost metering
│   ├── search_service.py    caching + metering facade over SearchProvider
│   ├── profile_extractor.py SERP result → RawProfile; website contact & social-link extraction
│   ├── deduplication_service.py  §3 union-find entity resolution
│   ├── relevance_service.py §5 evidence scoring, batched LLM verification, score-combination policy
│   ├── response_builder.py  internal groups → public contract (labels, ordering, scheme allow-list)
│   └── http.py              retry / back-off / error sanitisation
├── platforms/               one module per platform, self-registering via @register
│   ├── base.py              Platform, SiteSearchPlatform, DiscoveryContext, registry
│   ├── registry.py          enabled_platforms(ENABLED_PLATFORMS)
│   └── google.py linkedin.py x_platform.py youtube.py instagram.py facebook.py threads.py whatsapp.py email.py
└── utils/  validators · normalizers · cache · rate_limit · safe_fetch · metrics · logging
scripts/run_test_cases.py    runs the 5 mandatory queries, stores responses + measured summary
tests/                       unit, contract, architecture-seam and security tests (no network)
.github/workflows/ci.yml     ruff · pytest · bandit · pip-audit
```

### Architecture decisions (ADR summary)

| # | Decision | Why | Trade-off |
|---|---|---|---|
| 1 | Google SERP (`site:` on profile paths) as the discovery backbone; official APIs where they exist (YouTube) | Only authorized way to find LinkedIn/IG/FB/Threads profiles by topic + location without scraping or login | Bound by Google index coverage |
| 2 | Ports & adapters for LLM and search, wired in `container.py` | Swap vendors via env; tests inject fakes without monkeypatching | Slightly more files |
| 3 | LLM only for the 2 judgement tasks (intent, relevance); everything verifiable is deterministic | Cost, latency, reproducibility; no fabricated data can originate from the LLM | Heuristic fallback is less smart |
| 4 | LLM fallback chain (Anthropic → OpenAI → Gemini, each with ordered model candidates) | Availability; graceful degradation to rules when all fail | Slight variance between providers |
| 5 | Consolidate **before** scoring | A merged identity has more evidence → better relevance, fewer LLM candidates | Deviates from the brief's step order (deliberately) |
| 6 | LLM may veto, but may lift a score by ≤ 0.15 | Prompt-injection in scraped bios cannot promote a profile | LLM can't rescue weak-evidence profiles |
| 7 | Bulkhead per platform (timeout + exception isolation) and status per platform in the response | One platform outage never fails the request; transparent to the client | – |
| 8 | Per-request metrics (ContextVar) surfaced in `meta` + logs | **Measured** cost/latency for the LLM research, request correlation | Adds a field to the response |
| 9 | In-process cache & rate-limiter behind small interfaces | Zero infra for the prototype | Use Redis for >1 instance |
| 10 | Response contract enforced by Pydantic (`Literal` platforms, link scheme pattern, count consistency) | Output Rules §5 can't be violated by future code | – |

### Pipeline
1. **Validate** input (Pydantic; empty / non-alphabetic queries → 422).
2. **Understand** – one LLM call (JSON mode, temperature 0) returns `interest, audience, location{city,state,country},
   target_type, keywords, location_aliases, search_queries`; non-prospect queries → 400. Result cached per query.
3. **Discover** – all 9 platform modules run **concurrently**, each with its own timeout and error isolation;
   per-platform status is returned in `platforms[]`.
4. **Extract** – only URLs matching a *profile* path pattern are accepted (e.g. `linkedin.com/in/*`,
   `x.com/<handle>` but not `/status/`, `instagram.com/<user>` but not `/p/`). Names come from the result title –
   results without a name are dropped (never invented).
5. **Enrich** – business/personal websites found via Google are fetched (public HTML only, **robots.txt obeyed**
   per RFC 9309, identifying UA, SSRF-safe, no login) to read `mailto:`, `tel:`, `wa.me` links and outbound links
   to the owner's social profiles. Page snapshots are cached; the whole stage has a hard deadline.
6. **Validate contacts** – emails: RFC check (`email-validator`) + placeholder/asset blacklist; phones:
   `phonenumbers.is_valid_number` with the query country as default region, output E.164; WhatsApp: only
   explicit `wa.me`/`api.whatsapp.com` click-to-chat links (canonicalised to `https://wa.me/<E.164>`, number
   validated) or numbers *labelled* "WhatsApp" in the source; group invites are rejected. Emails found in a
   site's page text are kept only on the site's own domain (agency/vendor addresses dropped); explicit
   `mailto:` links are kept.
7. **Consolidate** (see §4) → **Score relevance** (see §5) → Pydantic-validated response.

---

## 3. Discovery sources & platform support

| Platform | Method | Status / limitation |
|---|---|---|
| Google | Serper.dev Google SERP API or Google Programmable Search JSON API | ✅ General discovery; listicles, directories, news, job boards and deep article pages are discarded – only profiles / prospect home pages are kept |
| LinkedIn | Google `site:linkedin.com/in` (and `/company` for business queries) | ✅ LinkedIn has no public people-search API; scraping linkedin.com is prohibited, so only Google-indexed public profiles are used |
| X | Google `site:x.com -inurl:status` | ✅ X API search is paid (Basic tier+) and returns posts, not location-filtered users; indexed profiles used |
| YouTube | **Official YouTube Data API v3** (`search?type=channel`, `regionCode`) when `YOUTUBE_API_KEY` set, else Google `site:youtube.com` | ✅ |
| Instagram | Google `site:instagram.com` (posts/reels excluded) | ✅ Graph API only covers business accounts you manage / business discovery by exact username |
| Facebook | Google `site:facebook.com` (groups/posts/events excluded) | ✅ Graph API has no public people/page search |
| Threads | Google `site:threads.net` | ✅ Threads API has no user search; index coverage is thin |
| WhatsApp | Google search for published `wa.me` links + links found on prospects' sites/bios | ⚠️ WhatsApp has no directory/search by design; only *self-published* click-to-chat links are returned |
| Email | Addresses appearing in indexed snippets and on prospects' own websites | ✅ Never guessed from name patterns |

Phone numbers are returned in `social_link` with `"platform": "Phone"` and a `tel:` link (requirement: "include
email and phone information inside the social_link array"). Prospect websites found through Google are emitted
with `"platform": "Google"`.

No platform authentication is bypassed, no private profile is accessed, and platform sites are never scraped
directly – only search APIs, official APIs and the prospect's own public website.

---

## 4. Duplicate detection & consolidation

Union-find over identity signals, strongest first:

1. Same normalised URL. Social hosts are canonicalised (`uk.`/`m.`/`www.` → registrable domain,
   `twitter.com → x.com`, case-folded handles; YouTube channel IDs keep case); other websites keep their host.
2. A profile/website **self-publishes a link** to another profile (e.g. company site links to its Instagram)
   **and** the names are compatible – a site linking to a client/partner never fuses two entities.
3. Same published **email, phone or WhatsApp** link.
4. Same handle (≥5 chars after normalisation) on two different platforms **and** compatible display names
   (`rapidfuzz` token-sort ≥ 70).

**Name similarity alone never merges two records**, so two different "John Smith"s stay separate
(covered by `test_consolidation_rules`, `test_site_linking_to_other_entity_not_merged`). The display name prefers LinkedIn > Facebook > YouTube > website > X …
Source URLs are kept in `sources[]` per prospect.

---

## 5. Relevance & filtering

Deterministic score from the public text (titles + snippets + site descriptions) of all merged profiles:

| Signal | Weight |
|---|---|
| interest term / LLM-generated synonym present (e.g. football, nfl, soccer) | 0.45 (+0.05 per extra, max +0.10) |
| location term / alias present (Washington DC, D.C., DMV…) | 0.35 |
| audience word present (owner, founder, …) | 0.10 |
| ≥2 platforms consolidated | 0.05 |
| published contact found | 0.05 |
| generic page pattern (top 10, list of, jobs…) | −0.40 |

Candidates ≥0.2 (max 30) are then sent in **one batched LLM call** that sees only that evidence and must answer
`relevant / score / reason`; `relevant=false` drops the prospect, otherwise score = 0.5·rules + 0.5·LLM.
Results below `MIN_RELEVANCE_SCORE` (0.4) are removed.

Every prospect carries `match_evidence` and `verification`:
* `verified` – both interest **and** location evidence appear in the public text.
* `inferred` – only part of the evidence was found (e.g. interest matches, location not stated).

---

## 6. API

### Request
```json
{ "query": "Restaurant owners in Dubai UAE" }
```

### Response (shape)
```json
{
  "success": true,
  "query": "Football lovers in Washington DC in USA",
  "total_prospects": 1,
  "understanding": {
    "interest": "Football", "audience": "Football lovers",
    "location": {"city": "Washington DC", "state": "District of Columbia", "country": "USA"},
    "target_type": "individual",
    "keywords": ["football", "nfl", "soccer", "fan"], "location_aliases": ["dc", "d.c."],
    "search_queries": ["..."], "source": "llm"
  },
  "prospects": [
    {
      "name": "<name from the public profile title>",
      "location": "Washington DC, USA",
      "social_link": [
        {"platform": "LinkedIn", "link": "https://linkedin.com/in/<handle>"},
        {"platform": "Instagram", "link": "https://instagram.com/<handle>"},
        {"platform": "Email", "link": "mailto:<published address>"}
      ],
      "relevance_score": 0.86,
      "match_evidence": ["interest: football, nfl", "location: washington dc", "cross-platform: 2 profiles"],
      "verification": "verified",
      "sources": ["https://www.linkedin.com/in/<handle>", "https://www.instagram.com/<handle>/"]
    }
  ],
  "platforms": [
    {"platform": "Google", "status": "ok", "results": 7},
    {"platform": "Threads", "status": "error", "detail": "timeout"}
  ],
  "meta": {
    "request_id": "3f9c0a1b2c4d", "latency_ms": 9840,
    "stages_ms": {"understand": 820, "discover": 6100, "enrich": 1900, "consolidate_score": 4, "verify": 1010},
    "search_calls": 16, "cache_hits": 0, "llm_calls": 2, "llm_models": ["claude-haiku-5-5"],
    "llm_input_tokens": 2750, "llm_output_tokens": 980, "llm_cost_usd": 0.001, "raw_profiles": 64
  }
}
```
(`meta` values above are illustrative of the shape only.)

The extra fields (`understanding`, `relevance_score`, `match_evidence`, `verification`, `sources`, `platforms`,
`meta`)
extend the required structure; `name`, `location`, `social_link[{platform, link}]` follow the spec exactly.

### Errors
| Case | HTTP | Body |
|---|---|---|
| empty / too short / non-text query | 422 | `{"success": false, "error": "query: ..."}` |
| LLM judges query is not a prospect search | 400 | `{"success": false, "error": "<reason>"}` |
| missing / invalid `X-API-Key` (when `API_KEYS` set) | 401 | error envelope |
| body > 4 KB | 413 | error envelope |
| rate limit exceeded | 429 | error envelope + `Retry-After` |
| server at max concurrency | 503 | error envelope + `Retry-After` |
| all sources down / not configured | 503 | full response, `success: false`, per-platform reasons in `platforms` |
| single platform fails | 200 | other platforms still returned, failure listed in `platforms` |

### Example
```bash
curl -s -X POST http://localhost:4000/prospect-discovery \
  -H 'Content-Type: application/json' \
  -d '{"query":"Cricket lovers in Ahmedabad India"}' | jq
```

Test queries required by the brief: `python scripts/run_test_cases.py` runs all five and writes the responses
plus a measured summary table (latency, prospects, verified count, search calls, LLM tokens & cost) to `samples/`.
Every log line carries the `request_id` that is also returned in the `X-Request-ID` header and `meta`.

> **Note:** results/screenshots of live runs must be produced with real API keys; this repository intentionally
> contains no sample "prospect" data so nothing here could be mistaken for discovered people.

---

## 7. Reliability, rate-limits & cost controls

* Shared `httpx.AsyncClient` with connection limit; per-request timeouts; per-platform bulkhead timeout
  (`PLATFORM_TIMEOUT_SECONDS`).
* LLM provider fallback chain; if every LLM fails the pipeline degrades to deterministic parsing/scoring.
* 429 / 5xx → exponential back-off honouring `Retry-After` (2 retries).
* TTL cache (in-process, swap for Redis) for LLM intents (only successful LLM parses are cached), every search
  query and YouTube calls; concurrent identical calls are collapsed by a per-key lock → repeated queries cost **0 API calls**.
* Website fetches bounded (`MAX_WEBSITE_FETCHES`, semaphore 4, 600 KB cap).
* ~16 search calls per new query (Serper ≈ $0.30–1.00 / 1k queries → ≈ $0.005–0.016 per request).

---

## 8. LLM research – cost, speed, accuracy

> **Sources & verification status (checked 30 Nov 2026).** Anthropic figures come from Anthropic's models,
> pricing and deprecation pages; Gemini figures from Google Cloud's model-versions and Vertex AI pricing pages
> (the Gemini API / AI Studio may price differently). OpenAI's documentation was not reachable from the research
> environment (HTTP 403), so OpenAI rows use the last known list prices and are marked *unverified*; the app does
> not depend on them being current (see model candidates below). Latency columns are **estimates**; measured
> figures for every request are reported in `meta` and by `scripts/run_test_cases.py`.

**Retirements found during verification:** `claude-3-5-haiku` (retired 19 Feb 2026), `gemini-2.0-flash`
(retired 1 Jun 2026) and `gemini-2.5-flash` (retired 20 Oct 2026) no longer serve requests. Earlier drafts of this
project used them; the defaults now point to active models, and each provider takes an ordered list of model
candidates so a future retirement falls through to the next model instead of failing.

### A. Comparison

| Provider | Model | Input / Output $ per 1M | Est. latency (this workload) | Fit for this task | Context | JSON support | Status |
|---|---|---|---|---|---|---|---|
| Anthropic | **claude-haiku-5-5** | 0.10 / 0.50 (prompts ≤ 100K) | fastest in Claude line-up; thinking disabled at `low` effort | Built for classification / extraction / routing | 1M | Structured outputs (`output_config.format`) | Active, retirement ≥ Oct 2027 |
| Anthropic | claude-haiku-4-5 | 1.00 / 5.00 | fast | Good | 200K | Structured outputs | Active (older) |
| OpenAI | gpt-4o-mini | 0.15 / 0.60 *(unverified)* | ~1 s intent, 2–4 s batch | Very good extraction | 128K | JSON mode / Structured Outputs | Still listed in OpenAI SDK model enum; lifecycle unverified |
| OpenAI | gpt-5.4-mini | *(unverified)* | reasoning model, slower | Strong | – | JSON mode | Listed in SDK (2026-03) |
| Google | gemini-3.5-flash-lite | 0.30 / 2.50 (Vertex, global) | fast; minimal thinking by default | Good for JSON extraction | 1M | `responseMimeType` / `responseSchema` | GA, retirement ≥ Jul 2027 |
| Google | gemini-3.5-flash | higher | moderate | Stronger | 1M | same | GA |

Token note: Claude Haiku 5.5 uses a newer tokenizer (~30 % more tokens for the same text than Haiku 4.5); the
estimates below include that.

### B. Selection per sub-task
| Sub-task | Needs | Choice |
|---|---|---|
| Query understanding | world knowledge (DC → District of Columbia, Ahmedabad → Gujarat), synonyms | small fast model, low effort |
| Search query generation | produced in the **same** call as understanding | – (no extra call) |
| Relevance classification | judgement over short evidence, batched | same model (or `RELEVANCE_MODEL`) – 1 batched call |
| JSON output | strict | JSON mode + tolerant parser + Pydantic validation + coercion; heuristic fallback |
| URLs / emails / phones / dedup | deterministic | **no LLM** (regex, `email-validator`, `phonenumbers`, rapidfuzz) |

### C. Cost optimisation (implemented)
* Only **2 LLM calls** per request: intent (+ search phrases) and one **batched** relevance check.
* Intent cached per normalised query; search results and page snapshots cached → repeat queries are free.
* Deterministic pre-filter: only candidates scoring ≥0.2 (max 30) reach the LLM, each truncated to ~250 chars.
* Thinking disabled / minimal and `low` effort where the provider supports it (thinking tokens are billed).
* `RELEVANCE_MODEL` can route the classification step to a smaller model.
* `LLM_RELEVANCE_CHECK=false` or `LLM_PROVIDER=none` for a zero-LLM-cost mode.
* Measured tokens and cost per request in `meta` (price table: `app/providers/llm.py`).

### D. Final recommendation

| Item | Value |
|---|---|
| Recommended provider / model | **Anthropic `claude-haiku-5-5`** – lowest verified price, active with a published retirement floor, positioned for exactly this kind of classification/extraction work |
| Estimated input tokens / request | ≈ 2.8K words-equivalent → **≈ 3.6K tokens** on the new tokenizer |
| Estimated output tokens / request | **≈ 1.4K** (thinking disabled) |
| Estimated LLM cost / request | 3.6K × $0.10/M + 1.4K × $0.50/M ≈ **$0.0011** (≈ $1.10 per 1,000 discoveries) |
| Expected LLM time | ≈ 2–4 s for both calls (estimate – measure with `scripts/run_test_cases.py`) |
| Fallbacks | `LLM_FALLBACK_PROVIDERS=openai,gemini` – gpt-4o-mini (≈ $0.0011/request at last known price) then gemini-3.5-flash-lite (≈ $0.0035/request) |
| Balance strategy | small model at low effort for both calls; deterministic validation everywhere possible; escalate (`*_MODEL`) only if measured precision on a labelled set drops; cache aggressively |

The chain skips providers without a key, so the service works with whichever single key you have.
Overall variable cost per uncached discovery ≈ **$0.017–0.02** (≈ 17 Serper queries at $1.00/1k + ≈ $0.001 LLM).

## 9. Time budgets & graceful degradation

| Stage | Bound | On exhaustion |
|---|---|---|
| LLM call (per provider, retries included) | `LLM_TIMEOUT_SECONDS` (20 s) | next provider → deterministic parser |
| Each platform | `PLATFORM_TIMEOUT_SECONDS` (35 s) | platform marked `error: timeout`, others continue |
| Website enrichment (whole stage) | `ENRICH_TIMEOUT_SECONDS` (15 s), 15 s per page total | unfinished sites returned un-enriched |
| Whole request | `REQUEST_BUDGET_SECONDS` (75 s) | optional stages (enrichment, LLM relevance) skipped |

Every degradation is reported in `meta.degraded` (e.g. `intent_heuristic_fallback`,
`llm_relevance_unavailable`, `enrich_skipped_budget`) so clients and dashboards can see reduced-quality answers.

## 10. Verifying every external call

| Call | Endpoint / format | How it is verified |
|---|---|---|
| Serper search | `POST google.serper.dev/search` `{q, num, gl}` + `X-API-KEY` → `organic[].{title,link,snippet}` | contract test; live 403 on bad key confirmed; `check_providers.py` runs a real query |
| OpenAI | `POST /v1/chat/completions`, `max_completion_tokens`, JSON mode; reasoning models without `temperature` | contract tests; live 401 on bad key confirmed; self-heals rejected params; model candidates |
| Gemini | `POST /v1beta/models/{m}:generateContent`, `x-goog-api-key`, `responseMimeType` | contract tests; live 400 `API_KEY_INVALID` on bad key confirmed |
| Anthropic | `POST /v1/messages`, `anthropic-version: 2023-06-01`, no prefill / sampling params, `thinking: disabled`, `effort: low` | contract tests vs. Haiku 5.5 migration guide; live 401 on bad key confirmed |
| YouTube Data API | `GET /youtube/v3/search?type=channel` + `x-goog-api-key` | live 400 on bad key confirmed (key header accepted); 100 quota units per call (10k/day default) |
| Websites | robots.txt + SSRF-safe GET | live fetch of python.org in `check_providers.py` and end-to-end run |

* `GET /health/ready` – token-free startup preflight of every LLM key/model (model-lookup endpoints).
* `python scripts/check_providers.py` – run before deploying; makes one tiny real call per dependency.
* CI builds the Docker image, runs it as non-root and smoke-tests `/health`, `/docs` and the graceful 503.
* **Corporate networks:** TLS-inspecting proxies (e.g. Zscaler) re-sign certificates and may redirect API calls.
  The app trusts the OS certificate store by default, and reports proxy redirects as a clear error instead of
  failing obscurely. If calls still fail locally, run from an unfiltered network or the deployed server.

## 11. Known limitations

* Coverage depends on what Google has indexed; Threads/WhatsApp return few results.
* Snippets are short, so many individuals land as `inferred` (interest found, location not stated).
* Location of social-only prospects is only set when the location appears in their public text (never assumed).
* In-memory cache is per-process; use Redis for multi-worker deployments.

## 12. Security

Reviewed with manual threat analysis + `bandit` (0 issues) + `pip-audit` (0 known CVEs, dependencies pinned).
Security regression tests: `tests/test_security.py`.

| Risk | Mitigation |
|---|---|
| SSRF via fetched websites / redirects | `app/utils/safe_fetch.py`: http(s) only, ports 80/443, no userinfo, every hop DNS-resolved and rejected unless **all** IPs are public (blocks loopback, RFC1918, link-local/metadata 169.254.169.254, IPv4-mapped IPv6); redirects followed manually (max 3) |
| Memory DoS from huge pages | responses streamed and cut at 600 KB; request bodies > 4 KB → 413 |
| Cost abuse of paid APIs | per-client sliding-window rate limit (`RATE_LIMIT_PER_MINUTE`/`PER_DAY` → 429 + `Retry-After`), global concurrency cap (→ 503), optional `X-API-Key` auth (`API_KEYS`, constant-time compare) |
| Credential leakage | keys only from env; Google/YouTube keys sent as `x-goog-api-key` header (never in URLs); `httpx`/`httpcore` loggers at WARNING; upstream error bodies logged server-side only, clients get `upstream error (HTTP 403)` |
| Prompt injection from scraped bios | untrusted text sanitised & fenced, system prompt instructs to treat it as data, LLM output length-bounded, and the LLM can veto but only lift a score by ≤0.15 above deterministic evidence |
| Unsafe links in output | final scheme allow-list (`https`, `http`, `mailto`, `tel`) |
| Info disclosure | `/health` returns only status; no server header; `nosniff`, `X-Frame-Options: DENY`, `no-store` headers |
| Container | non-root user, `--proxy-headers` with `FORWARDED_ALLOW_IPS` so rate limits see the real client IP |

**Residual risks / production notes**
* DNS rebinding: the IP check and the connection resolve DNS separately; a hostile DNS server with TTL 0 could
  still race it. Run the service with egress firewall rules blocking private ranges/metadata for full protection.
* Rate limiter and cache are in-process — use Redis when running multiple workers/instances.
* Set `API_KEYS` on the public demo if you want to prevent anonymous use (Swagger `/docs` still works via the
  header field).
* Chunked requests without `Content-Length` bypass the 4 KB pre-check (Pydantic still caps `query` at 300 chars);
  put a reverse-proxy body limit (e.g. nginx `client_max_body_size 4k`) in front.

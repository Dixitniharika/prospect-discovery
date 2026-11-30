"""Runs the five mandatory test queries against a running server and stores evidence for the submission.

    uvicorn app.main:app --port 4000            # with real keys in .env
    python scripts/run_test_cases.py [--base-url http://localhost:4000] [--api-key KEY]

Writes samples/<n>_<slug>.json (full response) and samples/summary.md (table with measured latency, counts,
search calls, LLM tokens and cost) – use these as the "logs demonstrating your implementation".
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

QUERIES = [
    "Football lovers in Washington DC in USA",
    "Digital marketing agency owners in New York USA",
    "Startup founders in London UK",
    "Cricket lovers in Ahmedabad India",
    "Restaurant owners in Dubai UAE",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:4000")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--out", default="samples")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    headers = {"X-API-Key": a.api_key} if a.api_key else {}
    rows = []
    with httpx.Client(base_url=a.base_url, timeout=180, headers=headers) as c:
        for i, q in enumerate(QUERIES, 1):
            t = time.perf_counter()
            r = c.post("/prospect-discovery", json={"query": q})
            wall = time.perf_counter() - t
            d = r.json()
            slug = re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")[:40]
            (out / f"{i}_{slug}.json").write_text(json.dumps(d, indent=2, ensure_ascii=False))
            m = d.get("meta", {})
            plat = {p["platform"]: p["status"] for p in d.get("platforms", [])}
            verified = sum(1 for p in d.get("prospects", []) if p.get("verification") == "verified")
            rows.append(f"| {i} | {q} | {r.status_code} | {d.get('total_prospects', 0)} | {verified} | "
                        f"{wall:.1f}s | {m.get('search_calls', '-')} | {m.get('llm_input_tokens', '-')}/"
                        f"{m.get('llm_output_tokens', '-')} | ${m.get('llm_cost_usd', 0):.5f} | "
                        f"{sum(1 for s in plat.values() if s == 'ok')}/{len(plat)} |")
            print(rows[-1])
            time.sleep(13)  # respect the default 5 req/min rate limit
    summary = ("| # | Query | HTTP | Prospects | Verified | Latency (measured) | Search calls | "
               "LLM tokens in/out | LLM cost | Platforms ok |\n|---|---|---|---|---|---|---|---|---|---|\n"
               + "\n".join(rows) + "\n")
    (out / "summary.md").write_text(summary)
    print(f"\nwrote {out}/summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

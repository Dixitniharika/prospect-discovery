"""LLM facade: primary provider + ordered fallbacks, with usage metering.

Callers never know which vendor answered; on timeout / HTTP error / malformed JSON the next provider is
tried, and if all fail `None` is returned so callers degrade to deterministic logic.
"""
import asyncio
import json
import logging
import time
from typing import Any

from app.providers.llm import LLMProvider
from app.services.http import UpstreamError
from app.utils import metrics

log = logging.getLogger(__name__)


class LLMService:
    def __init__(self, providers: list[LLMProvider], timeout: float = 20.0):
        self.providers, self.timeout = providers, timeout

    @property
    def available(self) -> bool:
        return bool(self.providers)

    @property
    def describe(self) -> str:
        return " -> ".join(f"{p.name}:{p.model}" for p in self.providers) or "none"

    async def json_completion(self, system: str, user: str, max_tokens: int = 600) -> dict[str, Any] | None:
        m = metrics.current()
        for p in self.providers:
            t0 = time.perf_counter()
            try:
                # hard deadline per provider (HTTP retries included) so a slow vendor can't stall the request
                res = await asyncio.wait_for(p.complete_json(system, user, max_tokens), timeout=self.timeout)
                if not isinstance(res.data, dict):
                    raise TypeError("non-object JSON")
            except (UpstreamError, TimeoutError, json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                log.warning("LLM %s:%s failed (%s); trying fallback", p.name, p.model, e.__class__.__name__)
                continue
            m.llm_calls += 1
            m.llm_input_tokens += res.input_tokens
            m.llm_output_tokens += res.output_tokens
            m.llm_cost_usd += res.cost_usd
            if res.model not in m.llm_models:
                m.llm_models.append(res.model)
            log.info("LLM %s:%s %.2fs in=%d out=%d", p.name, p.model, time.perf_counter() - t0,
                     res.input_tokens, res.output_tokens)
            return res.data
        return None

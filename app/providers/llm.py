"""LLM provider adapters (Strategy pattern) behind a single `LLMProvider` protocol.

Wire formats verified against the providers' current API documentation (Nov 2026):

* OpenAI  Chat Completions: `max_completion_tokens` (`max_tokens` is deprecated and rejected by reasoning
  models); `temperature` only for non-reasoning families; JSON mode via `response_format`.
* Gemini  generateContent (v1beta): `systemInstruction`, `generationConfig.responseMimeType`; Gemini 3.x
  models think by default (Flash-Lite defaults to minimal) and thinking tokens share `maxOutputTokens`, so the
  budget is padded and `thought` parts are skipped.
* Anthropic Messages: Claude Haiku 5.5 and other current models reject assistant prefill and non-default
  sampling parameters (400). We send neither; thinking is disabled at `low` effort and text blocks are selected
  by `type`.

Every adapter accepts an ordered list of model IDs. A model that the provider reports as missing/retired
(HTTP 404, or 400 "model not found") is skipped permanently for the process, and a request parameter that a
model rejects as unsupported is dropped and retried once – so a vendor deprecation degrades gracefully instead
of failing every request.
"""
import json
import logging
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.services.http import UpstreamError, request_json

log = logging.getLogger(__name__)

# USD per 1M tokens (input, output) from the providers' pricing pages (Nov 2026). Used only for the measured
# cost figure in `meta`; models missing here are reported with cost 0 and a warning.
PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
}
_warned_pricing: set[str] = set()


@dataclass
class LLMResult:
    data: dict
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def cost_usd(self) -> float:
        price = PRICING.get(self.model)
        if price is None:
            if self.model not in _warned_pricing:
                _warned_pricing.add(self.model)
                log.warning("no price configured for model %s; cost reported as 0", self.model)
            return 0.0
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1_000_000


class LLMProvider(Protocol):
    name: str
    model: str

    async def complete_json(self, system: str, user: str, max_tokens: int) -> LLMResult: ...

    async def preflight(self) -> tuple[bool, str]: ...


def _parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)  # tolerate code fences / prose around JSON
        if not m:
            raise
        return json.loads(m.group(0))


_MODEL_MISSING = re.compile(r"model[_ ]not[_ ]found|does not exist|not found for API version|is not supported for "
                            r"generateContent|unknown model|no longer available|has been (deprecated|retired)",
                            re.I)
_UNSUPPORTED_PARAM = re.compile(r"[Uu]nsupported (?:parameter|value)[^'\"`]*['\"`]([a-z_.]+)['\"`]|"
                                r"['\"`]([a-z_.]+)['\"`] (?:is not supported|is not allowed|not supported)|"
                                r"\b([a-z_]+(?:\.[a-z_]+)*): Extra inputs are not permitted|"
                                r"Unknown name \\?\"([A-Za-z_.]+)\\?\"", re.I)


def _model_missing(e: UpstreamError) -> bool:
    return e.status == 404 or (e.status == 400 and bool(_MODEL_MISSING.search(e.body)))


def _unsupported_param(e: UpstreamError) -> str | None:
    if e.status != 400:
        return None
    m = _UNSUPPORTED_PARAM.search(e.body)
    return next((g for g in m.groups() if g), None) if m else None


def _drop(body: dict, dotted: str) -> bool:
    """Remove a (possibly nested) key from the request body; True if something was removed."""
    if "." not in dotted:  # bare name: may live in a nested config object (e.g. generationConfig.thinkingConfig)
        if body.pop(dotted, None) is not None:
            return True
        return any(isinstance(v, dict) and v.pop(dotted, None) is not None for v in body.values())
    parts, cur = dotted.split("."), body
    for p in parts[:-1]:
        cur = cur.get(p) if isinstance(cur, dict) else None
        if cur is None:
            return False
    return isinstance(cur, dict) and cur.pop(parts[-1], None) is not None


class _BaseProvider:
    name = "base"

    def __init__(self, client: httpx.AsyncClient, api_key: str, models: list[str]):
        self.client, self.key = client, api_key
        self.models = [m for m in models if m] or ["unset"]
        self._dead: set[str] = set()

    @property
    def model(self) -> str:
        """Currently preferred live model."""
        return next((m for m in self.models if m not in self._dead), self.models[-1])

    def _body(self, model: str, system: str, user: str, max_tokens: int) -> dict:
        raise NotImplementedError

    def _model_url(self, model: str) -> str:
        raise NotImplementedError

    def _auth(self) -> dict:
        raise NotImplementedError

    async def preflight(self) -> tuple[bool, str]:
        """Cheap, token-free check that the key works and a candidate model exists (model lookup endpoint)."""
        for m in self.models:
            try:
                await request_json(self.client, "GET", self._model_url(m), retries=0, headers=self._auth(),
                                   timeout=10)
                self._dead.discard(m)
                return True, m
            except UpstreamError as e:
                if e.status in (401, 403) or "API_KEY" in e.body:
                    return False, "invalid API key or no permission"
                if _model_missing(e):
                    self._dead.add(m)
                    continue
                return False, str(e)  # network / proxy / outage – don't condemn the model
        return False, f"none of the models are available: {self.models}"

    async def _send(self, model: str, body: dict) -> LLMResult:
        raise NotImplementedError

    async def complete_json(self, system: str, user: str, max_tokens: int) -> LLMResult:
        last: UpstreamError | None = None
        for model in [m for m in self.models if m not in self._dead]:
            body = self._body(model, system, user, max_tokens)
            drops = 0
            while True:
                try:
                    return await self._send(model, body)
                except UpstreamError as e:
                    last = e
                    param = _unsupported_param(e)
                    if param and drops < 2 and _drop(body, param):
                        drops += 1
                        log.warning("%s:%s rejected parameter %r – retrying without it", self.name, model, param)
                        continue
                    break
            if _model_missing(last):
                log.error("%s model %r unavailable (retired or no access) – trying next candidate", self.name, model)
                self._dead.add(model)
                continue
            break  # auth / quota / content errors are not model-specific: let the next *provider* handle it
        raise last or UpstreamError(f"{self.name}: no usable model")


class OpenAIProvider(_BaseProvider):
    name = "openai"
    BASE = "https://api.openai.com/v1"

    @staticmethod
    def _is_reasoning(model: str) -> bool:
        return bool(re.match(r"^(o\d|gpt-5|gpt-6)", model))

    def _body(self, model, system, user, max_tokens):
        body = {"model": model, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self._is_reasoning(model):
            body["reasoning_effort"] = "low"
            body["max_completion_tokens"] = max_tokens + 2048  # reasoning tokens share this budget
        else:
            body["temperature"] = 0
            body["max_completion_tokens"] = max_tokens
        return body

    def _model_url(self, model):
        return f"{self.BASE}/models/{model}"

    def _auth(self):
        return {"Authorization": f"Bearer {self.key}"}

    async def _send(self, model, body):
        r = await request_json(self.client, "POST", f"{self.BASE}/chat/completions", json=body,
                               headers=self._auth(), timeout=30)
        choice = r["choices"][0]
        content = choice["message"].get("content")
        if not content:
            raise UpstreamError(f"openai empty content (finish_reason={choice.get('finish_reason')})")
        u = r.get("usage", {})
        return LLMResult(_parse_json(content), model, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))



class GeminiProvider(_BaseProvider):
    name = "gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta"

    def _body(self, model, system, user, max_tokens):
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"maxOutputTokens": max_tokens + 1024,  # room for (minimal) thinking
                                     "responseMimeType": "application/json"}}

    def _model_url(self, model):
        return f"{self.BASE}/models/{model}"

    def _auth(self):
        return {"x-goog-api-key": self.key}

    async def _send(self, model, body):
        r = await request_json(self.client, "POST", f"{self.BASE}/models/{model}:generateContent", json=body,
                               headers=self._auth(), timeout=30)
        cands = r.get("candidates") or []
        if not cands:
            reason = (r.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise UpstreamError(f"gemini returned no candidates ({reason})")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text:
            raise UpstreamError(f"gemini empty text (finishReason={cands[0].get('finishReason')})")
        u = r.get("usageMetadata", {})
        out_tokens = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)  # both are billed
        return LLMResult(_parse_json(text), model, u.get("promptTokenCount", 0), out_tokens)



class AnthropicProvider(_BaseProvider):
    name = "anthropic"
    BASE = "https://api.anthropic.com/v1"
    VERSION = "2023-06-01"

    def _auth(self):
        return {"x-api-key": self.key, "anthropic-version": self.VERSION}

    def _model_url(self, model):
        return f"{self.BASE}/models/{model}"

    def _body(self, model, system, user, max_tokens):
        return {"model": model, "max_tokens": max_tokens + 512,
                "system": system + "\nRespond with one JSON object only – no prose, no code fences.",
                "messages": [{"role": "user", "content": user}],  # no assistant prefill (rejected by 4.6+/5.x)
                "thinking": {"type": "disabled"},
                "output_config": {"effort": "low"}}

    async def _send(self, model, body):
        r = await request_json(self.client, "POST", f"{self.BASE}/messages", json=body, headers=self._auth(),
                               timeout=30)
        if r.get("stop_reason") == "refusal":
            raise UpstreamError("anthropic refusal")
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        if not text:
            raise UpstreamError(f"anthropic empty text (stop_reason={r.get('stop_reason')})")
        u = r.get("usage", {})
        return LLMResult(_parse_json(text), model, u.get("input_tokens", 0), u.get("output_tokens", 0))



def _models(csv: str) -> list[str]:
    return [m.strip() for m in csv.split(",") if m.strip()]


def build_provider(name: str, client: httpx.AsyncClient, settings, model: str | None = None) -> LLMProvider | None:
    name = name.strip().lower()
    if name == "openai" and settings.openai_api_key:
        return OpenAIProvider(client, settings.openai_api_key, _models(model or settings.openai_model))
    if name == "gemini" and settings.gemini_api_key:
        return GeminiProvider(client, settings.gemini_api_key, _models(model or settings.gemini_model))
    if name == "anthropic" and settings.anthropic_api_key:
        return AnthropicProvider(client, settings.anthropic_api_key, _models(model or settings.anthropic_model))
    return None


def build_chain(client: httpx.AsyncClient, settings, primary_model: str | None = None) -> list[LLMProvider]:
    """Primary (optionally with a model override) followed by configured fallbacks; unconfigured ones skipped."""
    chain = []
    for i, name in enumerate(settings.llm_chain):
        p = build_provider(name, client, settings, primary_model if i == 0 else None)
        if p:
            chain.append(p)
    return chain

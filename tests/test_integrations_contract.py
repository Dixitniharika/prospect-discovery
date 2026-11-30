"""Wire-format contract tests for every outbound integration (request shape + response parsing + failure modes).
Request shapes follow the providers' current API docs (see app/providers/llm.py docstring)."""
import asyncio
import json

import httpx
import pytest

from app.providers.llm import AnthropicProvider, GeminiProvider, OpenAIProvider
from app.providers.search import GoogleCSEProvider, SerperProvider
from app.services.http import UpstreamError, request_json


class Recorder:
    def __init__(self, responder):
        self.responder, self.requests = responder, []

    def __call__(self, req: httpx.Request):
        body = json.loads(req.content) if req.content else None
        self.requests.append((req.method, str(req.url), dict(req.headers), body))
        return self.responder(req, body, len(self.requests))


def run(provider_cls, responder, *args):
    rec = Recorder(responder)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(rec)) as c:
            p = provider_cls(c, *args)
            return await p.complete_json("sys", "user", 300), p
    return rec, go


def ok_openai(content='{"a": 1}'):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


# ---------------- OpenAI ----------------
def test_openai_non_reasoning_body():
    rec, go = run(OpenAIProvider, lambda r, b, n: ok_openai(), "k", ["gpt-4o-mini"])
    res, _ = asyncio.run(go())
    _, url, headers, body = rec.requests[0]
    assert url == "https://api.openai.com/v1/chat/completions" and headers["authorization"] == "Bearer k"
    assert body["max_completion_tokens"] == 300 and body["temperature"] == 0 and "max_tokens" not in body
    assert body["response_format"] == {"type": "json_object"} and res.data == {"a": 1}


def test_openai_reasoning_model_body():
    rec, go = run(OpenAIProvider, lambda r, b, n: ok_openai(), "k", ["gpt-5.4-mini"])
    asyncio.run(go())
    body = rec.requests[0][3]
    assert "temperature" not in body and body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] > 300  # room for reasoning tokens


def test_openai_retired_model_falls_through_to_next_candidate():
    def resp(r, b, n):
        if b["model"] == "gpt-4o-mini":
            return httpx.Response(404, json={"error": {"code": "model_not_found",
                                                       "message": "The model `gpt-4o-mini` does not exist"}})
        return ok_openai()
    rec, go = run(OpenAIProvider, resp, "k", ["gpt-4o-mini", "gpt-4.1-mini"])
    res, p = asyncio.run(go())
    assert res.model == "gpt-4.1-mini" and p.model == "gpt-4.1-mini"  # remembered as dead


def test_openai_unsupported_param_self_heals():
    def resp(r, b, n):
        if "temperature" in b:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'temperature' is not "
                                                                  "supported with this model.",
                                                       "param": "temperature"}})
        return ok_openai()
    rec, go = run(OpenAIProvider, resp, "k", ["gpt-4o-mini"])
    asyncio.run(go())
    assert len(rec.requests) == 2 and "temperature" not in rec.requests[1][3]


def test_openai_auth_error_does_not_burn_model_candidates():
    rec, go = run(OpenAIProvider, lambda r, b, n: httpx.Response(401, json={"error": {"code": "invalid_api_key"}}),
                  "bad", ["gpt-4o-mini", "gpt-4.1-mini"])
    with pytest.raises(UpstreamError) as e:
        asyncio.run(go())
    assert e.value.status == 401 and len(rec.requests) == 1


def test_openai_empty_content_is_error():
    rec, go = run(OpenAIProvider, lambda r, b, n: ok_openai(content=None), "k", ["gpt-4o-mini"])
    with pytest.raises(UpstreamError):
        asyncio.run(go())


# ---------------- Gemini ----------------
def test_gemini_body_and_thought_parts_skipped():
    def resp(r, b, n):
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": '{"x": 2}'}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "thoughtsTokenCount": 4}})
    rec, go = run(GeminiProvider, resp, "gk", ["gemini-3.5-flash-lite"])
    res, _ = asyncio.run(go())
    _, url, headers, body = rec.requests[0]
    assert url.endswith("/v1beta/models/gemini-3.5-flash-lite:generateContent") and headers["x-goog-api-key"] == "gk"
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["maxOutputTokens"] > 300 and "systemInstruction" in body
    assert res.data == {"x": 2} and res.output_tokens == 7  # thinking tokens are billed


def test_gemini_blocked_prompt_is_error():
    rec, go = run(GeminiProvider, lambda r, b, n: httpx.Response(200, json={"promptFeedback": {"blockReason":
                                                                                               "SAFETY"}}),
                  "gk", ["gemini-3.5-flash-lite"])
    with pytest.raises(UpstreamError):
        asyncio.run(go())


# ---------------- Anthropic ----------------
def test_anthropic_body_has_no_prefill_or_sampling_params():
    def resp(r, b, n):
        return httpx.Response(200, json={"content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                                     {"type": "text", "text": '```json\n{"y": 3}\n```'}],
                                         "stop_reason": "end_turn",
                                         "usage": {"input_tokens": 9, "output_tokens": 4}})
    rec, go = run(AnthropicProvider, resp, "ak", ["claude-haiku-5-5"])
    res, _ = asyncio.run(go())
    _, url, headers, body = rec.requests[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "ak" and headers["anthropic-version"] == "2023-06-01"
    assert body["messages"][-1]["role"] == "user"          # no assistant prefill
    assert not {"temperature", "top_p", "top_k"} & body.keys()
    assert body["thinking"] == {"type": "disabled"} and body["output_config"] == {"effort": "low"}
    assert res.data == {"y": 3}                             # text block chosen by type, code fence tolerated


def test_anthropic_refusal_is_error():
    rec, go = run(AnthropicProvider, lambda r, b, n: httpx.Response(200, json={"content": [], "stop_reason":
                                                                                "refusal"}),
                  "ak", ["claude-haiku-5-5"])
    with pytest.raises(UpstreamError):
        asyncio.run(go())


# ---------------- search providers ----------------
def test_serper_request_and_parse():
    rec = Recorder(lambda r, b, n: httpx.Response(200, json={"organic": [
        {"title": "T", "link": "https://x.com/a", "snippet": "S", "position": 1}, {"title": "no link"}]}))

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(rec)) as c:
            return await SerperProvider(c, "sk").search("q", "us", 10)
    rows = asyncio.run(go())
    _, url, headers, body = rec.requests[0]
    assert url == "https://google.serper.dev/search" and headers["x-api-key"] == "sk"
    assert body == {"q": "q", "num": 10, "gl": "us"} and [r.link for r in rows] == ["https://x.com/a"]


def test_cse_key_in_header_not_url():
    rec = Recorder(lambda r, b, n: httpx.Response(200, json={"items": [{"title": "T", "link": "https://a.b",
                                                                        "snippet": ""}]}))

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(rec)) as c:
            return await GoogleCSEProvider(c, "secret", "cx1").search("q", None, 10)
    asyncio.run(go())
    _, url, headers, _ = rec.requests[0]
    assert "secret" not in url and headers["x-goog-api-key"] == "secret"


# ---------------- transport-level ----------------
def test_proxy_redirect_is_reported_not_parsed():
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
                307, headers={"location": "https://gateway.zscloud.net/x"}))) as c:
            await request_json(c, "GET", "https://api.openai.com/v1/models/x", retries=0)
    with pytest.raises(UpstreamError) as e:
        asyncio.run(go())
    assert e.value.status == 307 and "zscloud" in e.value.body


def test_preflight_distinguishes_bad_key_from_missing_model():
    def handler(r):
        if r.url.path.endswith("gpt-4o-mini"):
            return httpx.Response(404, json={"error": {"code": "model_not_found"}})
        return httpx.Response(200, json={"id": "gpt-4.1-mini"})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await OpenAIProvider(c, "k", ["gpt-4o-mini", "gpt-4.1-mini"]).preflight()
    assert asyncio.run(go()) == (True, "gpt-4.1-mini")

    async def bad():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401))) as c:
            return await OpenAIProvider(c, "k", ["gpt-4o-mini"]).preflight()
    ok, detail = asyncio.run(bad())
    assert not ok and "key" in detail


def test_anthropic_rejected_output_config_is_dropped_and_retried():
    def resp(r, b, n):
        if "output_config" in b:
            return httpx.Response(400, json={"type": "error", "error": {
                "type": "invalid_request_error", "message": "output_config: Extra inputs are not permitted"}})
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"ok": true}'}],
                                         "stop_reason": "end_turn", "usage": {}})
    rec, go = run(AnthropicProvider, resp, "ak", ["claude-haiku-4-5"])
    res, _ = asyncio.run(go())
    assert res.data == {"ok": True} and "output_config" not in rec.requests[-1][3]

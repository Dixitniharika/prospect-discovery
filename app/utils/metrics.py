"""Per-request metrics carried through the async call tree via a ContextVar.

Gives *measured* (not estimated) numbers for the LLM/search cost analysis: calls, tokens, cache hits,
stage latencies. Surfaced in the response `meta` block and in the structured request log line.
"""
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class RequestMetrics:
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.perf_counter)
    search_calls: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cost_usd: float = 0.0
    llm_models: list[str] = field(default_factory=list)
    stages_ms: dict[str, int] = field(default_factory=dict)
    degraded: list[str] = field(default_factory=list)  # optional stages skipped / fallbacks used

    @contextmanager
    def stage(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.stages_ms[name] = self.stages_ms.get(name, 0) + int((time.perf_counter() - t) * 1000)

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started

    @property
    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self.started) * 1000)


_current: ContextVar[RequestMetrics | None] = ContextVar("request_metrics", default=None)


def start_request() -> RequestMetrics:
    m = RequestMetrics()
    _current.set(m)
    return m


def current() -> RequestMetrics:
    """Always returns an object (a throwaway one outside a request) so callers never need None checks."""
    m = _current.get()
    if m is None:
        m = RequestMetrics()
        _current.set(m)
    return m

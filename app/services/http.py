"""Shared HTTP helpers: TLS trust configuration, retry with 429 / 5xx back-off, error sanitisation."""
import asyncio
import logging
import ssl
from typing import Any

import httpx

log = logging.getLogger(__name__)

USER_AGENT = "ProspectDiscoveryBot/1.0 (+https://github.com/Shashish-Mishra/prospect-discovery)"


class UpstreamError(Exception):
    """Sanitised upstream failure. `status`/`body` are for internal decisions & logs only – never sent to
    API clients (the str() message is generic)."""

    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status, self.body = status, body


def build_ssl_context(ca_bundle: str = "", use_system_store: bool = True) -> ssl.SSLContext | bool:
    """Trust configuration for all outbound HTTPS.

    * `CA_BUNDLE` set           -> that PEM file is trusted (in addition to the defaults)
    * `USE_SYSTEM_TRUST_STORE`  -> OS trust store via `truststore` (works behind TLS-inspecting corporate
                                   proxies such as Zscaler, whose root CA is installed in the OS, not certifi)
    * otherwise                 -> httpx default (certifi)
    Verification is never disabled."""
    if use_system_store:
        try:
            import truststore

            ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            if ca_bundle:
                ctx.load_verify_locations(cafile=ca_bundle)
            return ctx
        except Exception as e:  # pragma: no cover - platform specific
            log.warning("system trust store unavailable (%s); falling back to certifi", e.__class__.__name__)
    if ca_bundle:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
        ctx.load_verify_locations(cafile=ca_bundle)
        return ctx
    return True


def _is_tls_error(e: Exception) -> bool:
    return "CERTIFICATE_VERIFY_FAILED" in str(e) or isinstance(e.__cause__, ssl.SSLError)


async def request_json(client: httpx.AsyncClient, method: str, url: str, *, retries: int = 2,
                       **kw: Any) -> Any:
    delay = 1.0
    host = httpx.URL(url).host
    for attempt in range(retries + 1):
        try:
            r = await client.request(method, url, **kw)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            if _is_tls_error(e):  # deterministic – retrying cannot help
                log.error("TLS verification failed for %s. Behind a TLS-inspecting proxy? Set "
                          "USE_SYSTEM_TRUST_STORE=true or CA_BUNDLE=/path/to/root.pem", host)
                raise UpstreamError("TLS verification failed") from e
            if attempt == retries:
                raise UpstreamError(f"network error: {e.__class__.__name__}") from e
        else:
            if r.is_redirect:
                # JSON APIs never redirect; a 3xx means a proxy (e.g. a corporate Zscaler gateway) intercepted it
                target = httpx.URL(r.headers.get("location", "")).host or "?"
                log.error("request to %s was redirected to %s – an intercepting proxy is in the way; run from an "
                          "unfiltered network or allow-list the API host", host, target)
                raise UpstreamError(f"unexpected redirect (HTTP {r.status_code})", r.status_code, target)
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == retries:
                    raise UpstreamError(f"upstream unavailable (HTTP {r.status_code})", r.status_code, r.text[:500])
                ra = r.headers.get("retry-after")
                await asyncio.sleep(min(float(ra), 10.0) if ra and ra.isdigit() else delay)
            elif r.status_code >= 400:
                # full upstream body stays in server logs only; client gets a generic message
                log.warning("upstream %s %s -> HTTP %s: %s", method, host, r.status_code, r.text[:300])
                raise UpstreamError(f"upstream error (HTTP {r.status_code})", r.status_code, r.text[:1000])
            else:
                try:
                    return r.json()
                except ValueError as e:
                    raise UpstreamError("upstream returned invalid JSON", r.status_code) from e
        await asyncio.sleep(delay)
        delay *= 2
    raise UpstreamError("unreachable")

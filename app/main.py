"""Application factory. `uvicorn app.main:app --port 4000`"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.deps import ApiError
from app.api.routes import router
from app.config import Settings, get_settings
from app.container import Container, build_container
from app.utils import metrics
from app.utils.logging import configure_logging

log = logging.getLogger("app")
MAX_BODY_BYTES = 4096


def error_body(message: str, query: str | None = None) -> dict:
    """Error envelope keeps the same top-level shape as a successful response."""
    return {"success": False, "query": query, "total_prospects": 0, "prospects": [], "error": message}


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or (container.settings if container else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = container or build_container(settings)
        c = app.state.container
        log.info("started: llm=%s relevance_llm=%s search=%s platforms=%s", c.intent_llm.describe,
                 c.relevance_llm.describe, c.discovery.search.provider.name if c.discovery.search.provider
                 else "none", [p.name for p in c.platforms])
        if not settings.api_key_set:
            log.warning("API_KEYS not set: endpoint is public (rate limit %d/min, %d/day per IP)",
                        settings.rate_limit_per_minute, settings.rate_limit_per_day)
        if c.discovery.search.provider is None:
            log.error("NO SEARCH PROVIDER CONFIGURED – set SERPER_API_KEY; discovery will return 503")

        async def _preflight():
            r = await c.preflight()
            for name, v in r["llm"].items():
                (log.info if v["ok"] else log.error)("preflight %s: %s", name, v)

        task = asyncio.create_task(_preflight()) if settings.startup_preflight else None
        yield
        if task and not task.done():
            task.cancel()
        await c.aclose()

    app = FastAPI(title="AI Prospect Discovery API", version="2.0.0", lifespan=lifespan,
                  description="Discovers real, public prospects across Google, LinkedIn, X, YouTube, Instagram, "
                              "Facebook, Threads, WhatsApp and Email from a natural-language query.")
    app.include_router(router)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        m = metrics.start_request()
        cl = request.headers.get("content-length")
        if cl and (not cl.isdigit() or int(cl) > MAX_BODY_BYTES):
            return JSONResponse(status_code=413, content=error_body("request body too large"))
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = m.request_id
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Cache-Control", "no-store")
        if request.url.path != "/health":
            log.info("%s %s -> %s in %dms", request.method, request.url.path, resp.status_code, m.elapsed_ms,
                     extra={"search_calls": m.search_calls, "cache_hits": m.cache_hits,
                            "llm_calls": m.llm_calls, "llm_cost_usd": round(m.llm_cost_usd, 6)})
        return resp

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content=error_body(exc.message), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        msg = "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in exc.errors())[:300]
        return JSONResponse(status_code=422, content=error_body(msg or "invalid request"))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content=error_body("Internal error during discovery"))

    return app


configure_logging(json_logs=os.getenv("LOG_JSON", "").lower() in ("1", "true"))
app = create_app()

if __name__ == "__main__":
    import uvicorn

    # local dev binds loopback by default; containers set HOST=0.0.0.0 explicitly (see Dockerfile)
    uvicorn.run("app.main:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "4000")),
                proxy_headers=True)

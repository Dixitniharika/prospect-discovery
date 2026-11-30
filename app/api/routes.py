import logging

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.deps import ApiError, discovery_slot, get_container, rate_limited
from app.container import Container
from app.schemas import DiscoveryRequest, DiscoveryResponse
from app.services.query_service import InvalidQueryError

log = logging.getLogger(__name__)
router = APIRouter()

_ERR = {"model": DiscoveryResponse}


@router.get("/health", tags=["ops"])
async def health():
    """Liveness: the process is up."""
    return {"status": "ok"}


@router.get("/health/ready", tags=["ops"])
async def ready(container: Container = Depends(get_container)):
    """Readiness: search configured and at least one LLM key/model verified (LLM is optional – without it the
    service runs in deterministic mode, reported as `degraded`)."""
    r = container.readiness or await container.preflight()
    search_ok = r["search"]["configured"]
    status = "ready" if search_ok and r["llm_ready"] else ("degraded" if search_ok else "not_ready")
    body = {"status": status, "search_configured": search_ok, "llm_ready": r["llm_ready"],
            "llm": {k: {"ok": v["ok"]} for k, v in r["llm"].items()}}  # no error details/keys exposed
    return JSONResponse(status_code=200 if search_ok else 503, content=body)


@router.post(
    "/prospect-discovery", tags=["discovery"], response_model=DiscoveryResponse, response_model_exclude_none=True,
    summary="Discover public prospects for a natural-language query",
    responses={400: _ERR, 401: _ERR, 413: _ERR, 422: _ERR, 429: _ERR, 503: _ERR},
    dependencies=[Depends(rate_limited), Depends(discovery_slot)],
)
async def prospect_discovery(req: DiscoveryRequest, container: Container = Depends(get_container)):
    try:
        result = await container.discovery.discover(req.query)
    except InvalidQueryError as e:
        raise ApiError(400, str(e)) from e
    if not result.success:  # every source down / unconfigured: same body, but an honest status code
        return JSONResponse(status_code=503, headers={"Retry-After": "60"},
                            content=result.model_dump(mode="json", exclude_none=True))
    return result

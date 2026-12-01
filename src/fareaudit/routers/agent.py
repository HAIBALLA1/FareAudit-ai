"""Investigation endpoint with structured technical-error responses."""

from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, Response
from starlette.concurrency import run_in_threadpool

from ..agent.errors import InvestigationError
from ..agent.schemas import InvestigationRequest, InvestigationResponse
from ..agent.service import InvestigationService, error_report, get_investigation_service
from ..agent.telemetry import logger

router = APIRouter(prefix="/agent", tags=["agent"])
_HTTP_CODES = {
    "llm_rate_limit": 429,
    "invalid_model_action": 502,
    "invalid_structured_output": 502,
    "invalid_citation": 502,
    "llm_request_rejected": 502,
    "llm_timeout": 504,
    "agent_timeout": 504,
    "internal_error": 500,
}


def service_factory() -> Callable[[], InvestigationService]:
    return get_investigation_service


@router.post(
    "/investigate",
    response_model=InvestigationResponse,
    responses={
        429: {"model": InvestigationResponse, "description": "Provider rate limit"},
        500: {"model": InvestigationResponse, "description": "Internal execution error"},
        502: {"model": InvestigationResponse, "description": "Invalid provider response"},
        503: {"model": InvestigationResponse, "description": "Provider or artifact unavailable"},
        504: {"model": InvestigationResponse, "description": "Investigation or provider timed out"},
    },
)
async def investigate(
    request: InvestigationRequest,
    response: Response,
    factory: Annotated[Callable[[], InvestigationService], Depends(service_factory)],
) -> InvestigationResponse:
    """Run a bounded investigation against the submitted trip and TLC corpus."""
    try:
        service = await run_in_threadpool(factory)
        result = await service.investigate(request)
    except InvestigationError as exc:
        result = error_report(request, exc.code)
        logger.info("investigation_unavailable", extra={
            "investigation_id": str(result.investigation_id), "error_code": exc.code,
        })
    if result.status == "error":
        response.status_code = _HTTP_CODES.get(result.error_code, 503)
    return result

"""
POST /enrich - the one new endpoint.

The route is deliberately thin. It does three things and delegates the rest:

  1. Let FastAPI + Pydantic reject a malformed body with 400 (see app/errors.py)
     BEFORE any model call. A request rejected here is free.
  2. Hand a validated record to the service.
  3. Translate the service's failures into honest HTTP status codes.

`response_model=EnrichResponse` is the second half of the contract: FastAPI
validates and filters what leaves the building, so even a bug in the service
cannot leak a field the caller was not promised.
"""

from __future__ import annotations

from fastapi import APIRouter, status

from app.errors import ApiError
from app.llm.schema import EnrichRequest, EnrichResponse
from app.llm.service import EnrichmentFailed
from app.llm.service import enrich as enrich_record

router = APIRouter(tags=["enrich"])


@router.post(
    "/enrich",
    response_model=EnrichResponse,
    status_code=status.HTTP_200_OK,
    summary="Enrich one scraped book record",
    responses={
        400: {"description": "Invalid input - the message names the offending field."},
        413: {"description": "The request would cost more tokens than the configured budget."},
        422: {"description": "The model could not produce a schema-valid answer, even after one repair."},
        429: {"description": "The provider rate-limited us, after our retries were exhausted."},
        502: {"description": "The provider failed (bad key, outage). Not retried when retrying cannot help."},
        504: {"description": "The model did not answer within the timeout."},
    },
)
def post_enrich(payload: EnrichRequest) -> EnrichResponse:
    """
    One record in, one validated enrichment out. No conversation, no memory.

    Everything interesting happens in app/llm/service.py; a route that contains
    business logic is a route you cannot test without HTTP.
    """
    try:
        return enrich_record(payload)
    except EnrichmentFailed as exc:
        # The service already logged and (where relevant) quarantined. All that is
        # left is to say it in HTTP - with a readable message and never a stack
        # trace, and never the model's raw text.
        raise ApiError(exc.status_code, exc.message, exc.code) from exc

"""
The whole endpoint in six lines, and this is the file that owns them:

    validate the input        ->  the route did it, before we spent a call
    build the prompt          ->  from a versioned file
    call the model            ->  with a timeout, and retries on the right errors
    parse + validate output   ->  against the schema
    repair once if it failed  ->  hand the model its own error message
    return clean JSON         ->  or a clear 422 - never raw model text

Stage 1 version: only the first and last lines exist yet. Stub mode answers, and
the endpoint's contract is already real and already testable. The model gets wired
in at Stage 2, which is the entire point of building it in this order - by the time
a model is involved, everything around it already works.
"""

from __future__ import annotations

import time

from app.config import PROMPT_VERSION, get_settings
from app.llm.schema import EnrichRequest, Enrichment, EnrichResponse, Meta
from app.llm.stub import stub_answer


def enrich(request: EnrichRequest) -> EnrichResponse:
    """Turn one validated record into one validated enrichment."""
    settings = get_settings()
    started = time.perf_counter()

    # Stub mode: no network, no tokens, no quota. The answer is fixed and valid.
    enrichment: Enrichment = stub_answer(request.title, request.description)

    return EnrichResponse(
        enrichment=enrichment,
        meta=Meta(
            prompt_version=PROMPT_VERSION,
            model="stub",
            source="stub",
            repairs=0,
            duration_ms=int((time.perf_counter() - started) * 1000),
            input_tokens=0,
            output_tokens=0,
            degraded=True,
        ),
    )

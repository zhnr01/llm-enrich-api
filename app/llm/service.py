"""
The whole endpoint in six lines, and this is the file that owns them:

    validate the input        ->  the route did it, before we spent a call
    build the prompt          ->  from a versioned file
    call the model            ->  with a timeout, and retries on the right errors
    parse + validate output   ->  against the schema
    repair once if it failed  ->  hand the model its own error message
    return clean JSON         ->  or a clear 422 - never raw model text

STAGE 2 VERSION: the first three lines are real now. The prompt is loaded from
prompts/enrich-v1.md and a live model answers it. Parsing and validation arrive in
Stage 3.

Note what this file does NOT do, even at this half-built stage: it does not return
the model's text to the caller. The Stage 2 checkpoint asks me to read three real
answers with my own eyes, and I do that with tools/stage2_read_answers.py, which
talks to the client directly. Widening the response schema to smuggle raw text out
"just for now" is how an API ends up with no contract at all - so the raw text is
logged and read locally instead of shipped.
"""

from __future__ import annotations

import time

from app.config import PROMPT_VERSION, get_settings
from app.llm.client import get_client
from app.llm.prompt import build_messages
from app.llm.schema import EnrichRequest, Enrichment, EnrichResponse, Meta
from app.llm.stub import stub_answer


def enrich(request: EnrichRequest) -> EnrichResponse:
    """Turn one validated record into one enrichment."""
    settings = get_settings()
    started = time.perf_counter()

    if settings.llm_stub:
        enrichment: Enrichment = stub_answer(request.title, request.description)
        return EnrichResponse(
            enrichment=enrichment,
            meta=Meta(
                prompt_version=PROMPT_VERSION,
                model="stub",
                source="stub",
                duration_ms=int((time.perf_counter() - started) * 1000),
                degraded=True,
            ),
        )

    # Build the prompt from the versioned file, keeping the untrusted record in a
    # separate user message, then call the model with the timeout/retry policy.
    completion = get_client().complete(build_messages(request))

    # Stage 3 replaces this placeholder with parse -> validate -> repair once.
    # Until then the call is real but its answer is not yet trusted, and the meta
    # says so out loud rather than quietly.
    print(f"[stage2] raw model output: {completion.text[:500]}")
    enrichment = stub_answer(request.title, request.description)

    return EnrichResponse(
        enrichment=enrichment,
        meta=Meta(
            prompt_version=PROMPT_VERSION,
            model=completion.model,
            source="live-unvalidated",
            duration_ms=completion.duration_ms,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            degraded=True,
        ),
    )

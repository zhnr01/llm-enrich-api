"""
The whole endpoint, in the six lines from the assignment:

    validate the input        ->  the route did it, before we spent a call
    build the prompt          ->  from a versioned file
    call the model            ->  with a timeout, and retries on the right errors
    parse + validate output   ->  against the schema
    repair once if it failed  ->  hand the model its own error message
    return clean JSON         ->  or a clear 422 - never raw model text

Reading order in `enrich()` follows that list top to bottom, and every branch out
of it ends in one of exactly two places: a validated `Enrichment`, or a raised
`EnrichmentFailed` carrying an honest HTTP status. There is no third path where
something unvalidated escapes, because that is the only property that makes this
endpoint safe to put in front of anything.

Cheapest checks first, deliberately: kill switch, then stub, then cache, then
token budget, and only then a network call. Each one is a call we did not pay for.
"""

from __future__ import annotations

import hashlib
import json
import time

from app.config import PROMPT_VERSION, get_settings
from app.llm.client import (
    Completion,
    LLMRateLimited,
    LLMTimeout,
    LLMUnavailable,
    get_client,
)
from app.llm.parse import ParseFailure, parse_and_validate
from app.llm.prompt import build_messages, build_repair_messages, render_record
from app.llm.quarantine import log_call, quarantine
from app.llm.schema import EnrichRequest, Enrichment, EnrichResponse, Meta
from app.llm.stub import fallback_answer, stub_answer


class EnrichmentFailed(RuntimeError):
    """
    A failure the route should turn into an HTTP status.

    The service decides *what went wrong*; the route decides how to say it in
    HTTP. Keeping the status code here (rather than raising HTTPException from a
    service) means this module stays testable without a web framework.
    """

    def __init__(self, status_code: int, message: str, code: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code


# --------------------------------------------------------------------------- cache
# Optional extra. A tiny in-memory cache, and the one rule that makes it correct:
# the key includes the prompt version and the model, because changing either makes
# yesterday's answers stale. Worth it here because re-running the eval set and
# re-enriching the same scraped records are both exactly repeated inputs; it would
# be nearly worthless for free-text support tickets, where nothing ever repeats.
_CACHE: dict[str, Enrichment] = {}
_CACHE_MAX = 256


def _cache_key(request: EnrichRequest, model: str) -> str:
    payload = render_record(request)
    return hashlib.sha256(f"{PROMPT_VERSION}|{model}|{payload}".encode("utf-8")).hexdigest()


def cache_stats() -> dict[str, int]:
    return {"entries": len(_CACHE), "max": _CACHE_MAX}


def clear_cache() -> None:
    _CACHE.clear()


# ------------------------------------------------------------------ token budgeting
def estimate_tokens(text: str) -> int:
    """
    Rough token count: ~4 characters per token, which is close enough for a budget.

    A real tokenizer (tiktoken) would be exact, but exactness is not the point -
    refusing a 40,000-token request *before* sending it is. Measuring badly beats
    discovering the price on an invoice.
    """
    return max(1, len(text) // 4)


def _meta(
    *,
    model: str,
    source: str,
    repairs: int = 0,
    duration_ms: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    degraded: bool = False,
) -> Meta:
    return Meta(
        prompt_version=PROMPT_VERSION,
        model=model,
        source=source,
        repairs=repairs,
        duration_ms=duration_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        degraded=degraded,
    )


def _call_model(messages: list[dict[str, str]]) -> Completion:
    """
    One model call, with provider failures translated into honest HTTP statuses.

    This is where Stage 4's policy becomes visible to a caller: a slow model is a
    504, an exhausted rate limit is a 429, a bad key is a 502. None of them is a
    stack trace, and none of them is a 200 containing an apology.
    """
    try:
        return get_client().complete(messages)
    except LLMTimeout as exc:
        log_call(
            prompt_version=PROMPT_VERSION,
            model=get_settings().llm_model,
            input_tokens=0,
            output_tokens=0,
            duration_ms=int(get_settings().llm_timeout_seconds * 1000),
            repairs=0,
            outcome="timeout",
        )
        raise EnrichmentFailed(504, str(exc), "model_timeout") from exc
    except LLMRateLimited as exc:
        log_call(
            prompt_version=PROMPT_VERSION,
            model=get_settings().llm_model,
            input_tokens=0,
            output_tokens=0,
            duration_ms=0,
            repairs=0,
            outcome="rate_limited",
        )
        raise EnrichmentFailed(429, str(exc), "rate_limited") from exc
    except LLMUnavailable as exc:
        log_call(
            prompt_version=PROMPT_VERSION,
            model=get_settings().llm_model,
            input_tokens=0,
            output_tokens=0,
            duration_ms=0,
            repairs=0,
            outcome="provider_error",
        )
        raise EnrichmentFailed(502, str(exc), "provider_error") from exc


def enrich(request: EnrichRequest) -> EnrichResponse:
    """Turn one validated record into one validated enrichment, or fail honestly."""
    settings = get_settings()
    started = time.perf_counter()

    # 1. Kill switch. Checked first because when it is off, nothing else matters.
    #    Answers immediately, deterministically, and admits it in `degraded`.
    if not settings.llm_enabled:
        log_call(
            prompt_version=PROMPT_VERSION,
            model="none",
            input_tokens=0,
            output_tokens=0,
            duration_ms=0,
            repairs=0,
            outcome="disabled",
            source="fallback",
        )
        return EnrichResponse(
            enrichment=fallback_answer(request.title),
            meta=_meta(
                model="none",
                source="fallback",
                duration_ms=int((time.perf_counter() - started) * 1000),
                degraded=True,
            ),
        )

    # 2. Stub mode. No network, no tokens, no quota - a fixed schema-valid answer.
    if settings.llm_stub:
        log_call(
            prompt_version=PROMPT_VERSION,
            model="stub",
            input_tokens=0,
            output_tokens=0,
            duration_ms=0,
            repairs=0,
            outcome="ok",
            source="stub",
        )
        return EnrichResponse(
            enrichment=stub_answer(request.title, request.description),
            meta=_meta(
                model="stub",
                source="stub",
                duration_ms=int((time.perf_counter() - started) * 1000),
                degraded=True,
            ),
        )

    # 3. Cache. A hit is a call we do not make and do not pay for.
    key = _cache_key(request, settings.llm_model)
    if settings.llm_cache_enabled and key in _CACHE:
        log_call(
            prompt_version=PROMPT_VERSION,
            model=settings.llm_model,
            input_tokens=0,
            output_tokens=0,
            duration_ms=0,
            repairs=0,
            outcome="ok",
            source="cache",
            cached=True,
        )
        return EnrichResponse(
            enrichment=_CACHE[key],
            meta=_meta(
                model=settings.llm_model,
                source="cache",
                duration_ms=int((time.perf_counter() - started) * 1000),
            ),
        )

    # 4. Token budget. Measure before spending, and refuse rather than discover.
    messages = build_messages(request)
    estimated = sum(estimate_tokens(message["content"]) for message in messages)
    if estimated > settings.llm_max_input_tokens:
        raise EnrichmentFailed(
            413,
            f"This request is too large to process: about {estimated} tokens, "
            f"limit is {settings.llm_max_input_tokens}. Shorten the description.",
            "input_too_large",
        )

    # 5. Call the model, then treat its answer as untrusted input.
    completion = _call_model(messages)
    enrichment, failure = parse_and_validate(completion.text)
    repairs = 0
    total_input = completion.input_tokens
    total_output = completion.output_tokens
    duration_ms = completion.duration_ms

    # 6. Repair once - and only once. The model gets its own broken answer plus the
    #    exact validation error. One extra call is a good trade for a large majority
    #    of failures; a loop of them is how you burn a day's quota on one record.
    if failure is not None:
        repairs = 1
        repair_completion = _call_model(
            build_repair_messages(request, failure.raw, failure.error)
        )
        total_input += repair_completion.input_tokens
        total_output += repair_completion.output_tokens
        duration_ms += repair_completion.duration_ms

        enrichment, second_failure = parse_and_validate(repair_completion.text)

        # 7. Give up cleanly: quarantine the evidence, log the cost, return 422.
        #    Never crash, and never invent a default and pretend it worked.
        if second_failure is not None:
            quarantine(
                prompt_version=PROMPT_VERSION,
                model=completion.model,
                stage=second_failure.stage,
                error=second_failure.error,
                raw_output=second_failure.raw,
                request_payload=json.loads(render_record(request)),
                repairs=repairs,
            )
            log_call(
                prompt_version=PROMPT_VERSION,
                model=completion.model,
                input_tokens=total_input,
                output_tokens=total_output,
                duration_ms=duration_ms,
                repairs=repairs,
                outcome="rejected",
                attempts=completion.attempts + repair_completion.attempts,
            )
            raise EnrichmentFailed(
                422,
                "The model could not produce a valid answer for this record, even "
                "after one repair attempt. The raw output has been quarantined for "
                "review and nothing was returned unvalidated.",
                "model_output_invalid",
            )

    assert enrichment is not None  # both branches above guarantee this

    if settings.llm_cache_enabled:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = enrichment

    log_call(
        prompt_version=PROMPT_VERSION,
        model=completion.model,
        input_tokens=total_input,
        output_tokens=total_output,
        duration_ms=duration_ms,
        repairs=repairs,
        outcome="repaired" if repairs else "ok",
        attempts=completion.attempts,
    )

    # 8. Return clean JSON. The `Enrichment` here has been through the schema; the
    #    model's raw text is in the log and nowhere else.
    return EnrichResponse(
        enrichment=enrichment,
        meta=_meta(
            model=completion.model,
            source="live",
            repairs=repairs,
            duration_ms=duration_ms,
            input_tokens=total_input,
            output_tokens=total_output,
        ),
    )

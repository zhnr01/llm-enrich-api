"""
The API, with one LLM-backed endpoint bolted onto it.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs

Startup deliberately says out loud which provider, which model, and whether the
model is even switched on. An AI feature whose current mode you cannot read off
the first line of the logs is an AI feature you will misdiagnose.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, status
from fastapi.responses import RedirectResponse

from app.config import PROMPT_VERSION, get_settings
from app.errors import register_error_handlers
from app.routers import enrich

DESCRIPTION = """
**One request in, one structured answer out.** `POST /enrich` takes a messy
scraped book record, asks a language model to make three narrow judgements, and
returns JSON that has been validated against a schema written before the model was
ever called.

This is not a chatbot. There is no conversation and no memory: the same record
always gets the same treatment, which is what makes it testable, cacheable and
cheap.

### What it guarantees
| Guarantee | How |
|---|---|
| Same field names, every time | `Enrichment` in `app/llm/schema.py`, `extra="forbid"` |
| Category is from a list *I* wrote | Pydantic `Enum`s - an invented category is a failure |
| Raw model text never reaches you | The response has nowhere to put it |
| A slow model cannot hang your request | 30 s timeout, then `504` |
| A wrong answer is repaired once, then refused | one repair retry, then `422` + quarantine log |
| Someone can turn the model off without a deploy | `LLM_ENABLED=false` |

### Status codes
| Code | Meaning here |
|------|--------------|
| 200 | Valid enrichment (see `meta.source` for where it came from) |
| 400 | Your input was malformed - the message names the field. No model call was made. |
| 422 | The model could not produce a schema-valid answer, even after one repair. |
| 429 | The provider's rate limit, after our retries were exhausted. |
| 503 | Enrichment is switched off (kill switch). |
| 504 | The model did not answer inside the timeout. |

Every error responds with `{"error": "...", "code": "..."}`.
"""


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Fail fast on bad config, and say plainly what mode we are in."""
    settings = get_settings()
    settings.validate()

    if settings.llm_stub:
        mode = "STUB (no model calls, fixed answers)"
    elif not settings.llm_enabled:
        mode = "DISABLED by kill switch (deterministic fallback)"
    else:
        mode = f"LIVE via {settings.provider_label}, model={settings.llm_model}"

    print(f"Server running on port {settings.port}")
    print(f"  enrichment : {mode}")
    print(f"  prompt     : {PROMPT_VERSION}")
    print(f"  timeout    : {settings.llm_timeout_seconds}s (SDK default of 600s overridden)")
    print(f"  retries    : {settings.llm_max_retries} of our own (SDK's own retries disabled)")

    yield


app = FastAPI(
    title="Book Enrichment API",
    version="1.0.0",
    description=DESCRIPTION,
    lifespan=lifespan,
    openapi_tags=[
        {"name": "enrich", "description": "The LLM-backed endpoint. One record in, one judgement out."},
        {"name": "ops", "description": "Health and current mode. No model calls."},
    ],
)

register_error_handlers(app)
app.include_router(enrich.router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Send curious humans to the interactive docs."""
    return RedirectResponse(url="/docs")


@app.get(
    "/health",
    tags=["ops"],
    status_code=status.HTTP_200_OK,
    summary="Health check and current enrichment mode",
    description=(
        "Liveness probe that also reports whether the model is live, stubbed or "
        "killed - so an on-call human can answer 'is the AI on?' without reading code. "
        "Never returns the API key."
    ),
)
def health() -> dict[str, object]:
    settings = get_settings()
    return {
        "status": "ok",
        "enrichment": {
            "enabled": settings.llm_enabled,
            "stub": settings.llm_stub,
            "provider": settings.provider_label,
            "model": settings.llm_model if settings.calls_model else None,
            "prompt_version": PROMPT_VERSION,
            "timeout_seconds": settings.llm_timeout_seconds,
        },
    }

"""
Stage 2 - the prompt is a specification, and a specification is a file.

Why it is not a string inside the route handler:

  * It gets a version number, and that version travels with every log line, every
    cache key and every quarantined record. When quality moves, I can say which
    prompt was live.
  * It goes through code review like any other change, and `git diff` shows a
    reviewer exactly what changed in the spec.
  * Nobody has to escape a 4 KB document into Python quotes to edit it.

The other half of this module is the wall between instructions and content. The
user's record goes in a *user* message, JSON-encoded, never concatenated into the
system prompt. Two reasons: the model weights the roles differently, and JSON
encoding means a quote or a newline in a scraped blurb cannot break out of its own
field and start looking like an instruction.
"""

from __future__ import annotations

import json
from functools import lru_cache

from app.config import PROMPT_VERSION, PROMPTS_DIR
from app.llm.schema import EnrichRequest

Message = dict[str, str]


@lru_cache(maxsize=4)
def load_prompt(version: str = PROMPT_VERSION) -> str:
    """
    Read prompts/<version>.md from disk, once per process.

    A missing prompt file is a deployment error, not a runtime surprise, so it
    raises loudly with the path it looked for.
    """
    path = PROMPTS_DIR / f"{version}.md"
    if not path.is_file():
        raise RuntimeError(
            f"Prompt file not found: {path}. The prompt is a versioned file - "
            "create it, or point PROMPT_VERSION at one that exists."
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise RuntimeError(f"Prompt file {path} is empty.")
    return text


def render_record(request: EnrichRequest) -> str:
    """
    Serialise the caller's record as JSON for the user message.

    `ensure_ascii=False` keeps real characters readable (and cheaper in tokens)
    while json.dumps still escapes quotes, braces and newlines. This is the
    cheap, boring half of prompt-injection defence: hostile text stays trapped
    inside a JSON string value where it is data, not a new instruction.
    """
    payload = {
        "title": request.title,
        "description": request.description,
        "price_gbp": request.price_gbp,
        "availability_text": request.availability_text,
    }
    return json.dumps(payload, ensure_ascii=False)


def build_messages(request: EnrichRequest, version: str = PROMPT_VERSION) -> list[Message]:
    """The first call: system spec + the untrusted record, kept apart."""
    return [
        {"role": "system", "content": load_prompt(version)},
        {"role": "user", "content": render_record(request)},
    ]


def build_repair_messages(
    request: EnrichRequest,
    broken_output: str,
    validation_error: str,
    version: str = PROMPT_VERSION,
) -> list[Message]:
    """
    The repair call: the same spec, the model's own broken answer, and the exact
    reason it was rejected.

    This is the single highest-value fifteen lines in the project. A model that
    produced `"category": "thriller"` does not need a cleverer prompt, it needs to
    be told which word was wrong - and it fixes it on the second try most of the
    time. Note the broken answer arrives as an *assistant* message, because that
    is what it was, and the correction as a *user* message, because that is who is
    speaking.
    """
    return [
        {"role": "system", "content": load_prompt(version)},
        {"role": "user", "content": render_record(request)},
        {"role": "assistant", "content": broken_output[:4000]},
        {
            "role": "user",
            "content": (
                "Your previous answer was rejected because it did not match the required "
                f"schema.\n\nValidation error:\n{validation_error}\n\n"
                "Return ONLY the corrected JSON object. Seven keys exactly: category, "
                "audience, summary, quality_flags, confidence, needs_review, reason. "
                "Every category, audience and flag value must come from the allowed lists "
                "in your instructions. No prose, no code fence, no extra keys."
            ),
        },
    ]

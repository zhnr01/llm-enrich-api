"""
Stage 3 - the model's answer is untrusted input, so this is the airlock.

Two steps, deliberately kept apart, because conflating them is the mistake this
stage exists to correct:

  extract_json_object()  Is there a JSON object in this text at all?  (syntax)
  validate()             Is it MY object, with MY field names and MY values?  (meaning)

`json.loads` succeeding proves nothing. `{"category": "unicorn"}` parses perfectly
and is still garbage. Week 6's rule applies without modification: normalize,
validate, quarantine - and never let unvalidated data past this line.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pydantic import ValidationError

from app.llm.schema import Enrichment

# ```json ... ``` or plain ``` ... ```  - models add a code fence when asked not to.
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
# <think>...</think> - reasoning models narrate before answering. Stage 2 showed
# the nano model spending 600+ tokens thinking out loud, so this is not theoretical.
_THINK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)


class ParseError(ValueError):
    """No JSON object could be found in the model's text."""


@dataclass
class ParseFailure:
    """A rejection, with the exact reason - because the reason gets fed back."""

    stage: str  # "parse" or "validate"
    error: str
    raw: str


def _balanced_object(text: str) -> str | None:
    """
    Find the first complete, brace-balanced JSON object in a blob of text.

    A naive `text[text.find("{"):text.rfind("}") + 1]` breaks the moment the model
    writes prose containing a brace, or emits two objects. This walks the string
    tracking depth, and - importantly - ignores braces inside string literals,
    because a book blurb absolutely will contain one.
    """
    start = -1
    depth = 0
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth:
                depth -= 1
                if depth == 0 and start != -1:
                    return text[start : index + 1]

    return None


def extract_json_object(text: str) -> dict:
    """
    Get a dict out of whatever the model said, or raise ParseError.

    Handles, in order: reasoning blocks, code fences, "Sure! Here's the JSON:"
    preambles, and trailing commentary. Everything here is a real behaviour I
    watched a free model produce, not defensive paranoia.
    """
    if not text or not text.strip():
        raise ParseError("The model returned an empty response.")

    cleaned = _THINK.sub("", text).strip()

    fenced = _FENCE.search(cleaned)
    candidate = fenced.group(1).strip() if fenced else cleaned

    # Fast path: the model did as it was told.
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Slow path: dig the object out of surrounding prose.
        block = _balanced_object(candidate) or _balanced_object(cleaned)
        if block is None:
            preview = cleaned[:200].replace("\n", " ")
            raise ParseError(
                f"No JSON object found in the model's response. It began: {preview!r}"
            ) from None
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError as exc:
            raise ParseError(f"Found a JSON-looking block but it did not parse: {exc.msg}") from exc

    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        # Some models wrap a single answer in an array. Accept it; one object was
        # asked for and exactly one object is present.
        parsed = parsed[0]

    if not isinstance(parsed, dict):
        raise ParseError(
            f"The model returned a JSON {type(parsed).__name__}, not an object."
        )

    return parsed


def format_validation_error(exc: ValidationError) -> str:
    """
    Turn Pydantic's error list into a short, blunt sentence per problem.

    This string is not just for humans - it is pasted into the repair prompt, so it
    has to name the field and say what was wrong in terms the model can act on.
    Pydantic's raw JSON is long and full of URLs that waste tokens.
    """
    lines: list[str] = []
    for error in exc.errors()[:6]:
        location = ".".join(str(part) for part in error["loc"]) or "(root)"
        message = error["msg"]
        given = error.get("input")
        if isinstance(given, (str, int, float, bool)) or given is None:
            lines.append(f"- {location}: {message} (you sent: {given!r})")
        else:
            lines.append(f"- {location}: {message}")
    return "\n".join(lines) or "Unknown validation error."


def validate(payload: dict) -> Enrichment:
    """
    Check the parsed object against the schema. Raises ValidationError on failure.

    This is the line where a plausible-looking dict becomes a trusted object. Note
    that nothing is coerced or defaulted to make it pass: an answer that needs
    guessing to be valid is an answer that should be repaired or refused.
    """
    return Enrichment.model_validate(payload)


def parse_and_validate(text: str) -> tuple[Enrichment | None, ParseFailure | None]:
    """
    The whole airlock in one call: (enrichment, None) or (None, failure).

    Returning a failure object instead of raising is deliberate - the caller needs
    the failure's *contents* to build the repair prompt, and control flow that
    carries data is clearer than an exception that has to be unpacked.
    """
    try:
        payload = extract_json_object(text)
    except ParseError as exc:
        return None, ParseFailure("parse", str(exc), text)

    try:
        return validate(payload), None
    except ValidationError as exc:
        return None, ParseFailure("validate", format_validation_error(exc), text)

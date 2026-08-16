"""
The airlock, tested offline. Zero model calls, zero tokens, runs in milliseconds.

Every "ugly output" case here is a real behaviour I watched a free model produce
while building this - the code fence, the "Sure! Here's the JSON:" preamble, the
<think> block, and the content-safety model that answered in prose. Locking them
into tests means the parser cannot regress the next time I touch it.

The BAD cases matter more than the good ones. They are the difference between
"json.loads worked" and "this is my object": a perfectly well-formed JSON document
with `"category": "unicorn"` must be rejected, and a schema that accepted it would
make every downstream consumer defend itself.

Run:  python -m pytest tests/ -q
"""

from __future__ import annotations

import pytest

from app.llm.parse import ParseError, extract_json_object, parse_and_validate

GOOD = (
    '{"category":"fiction","audience":"adult","summary":"A novel about a family.",'
    '"quality_flags":[],"confidence":0.8,"needs_review":false,'
    '"reason":"Clear literary fiction framing."}'
)


# --------------------------------------------------------------- shapes we accept
@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("plain", GOOD),
        ("code fence", f"```json\n{GOOD}\n```"),
        ("bare fence", f"```\n{GOOD}\n```"),
        ("preamble + fence", f"Sure! Here's the JSON:\n```json\n{GOOD}\n```\nHope that helps."),
        ("reasoning block", f"<think>Looks literary, so fiction.</think>\n{GOOD}"),
        ("single-item array", f"[{GOOD}]"),
        ("trailing prose", f"{GOOD}\n\nLet me know if you need anything else!"),
        ("leading whitespace", f"\n\n   {GOOD}"),
    ],
)
def test_accepts_the_many_ways_a_model_wraps_json(label: str, text: str) -> None:
    enrichment, failure = parse_and_validate(text)
    assert failure is None, f"{label} should have parsed: {failure}"
    assert enrichment is not None
    assert enrichment.category.value == "fiction"


def test_brace_inside_a_string_does_not_confuse_the_scanner() -> None:
    """A book blurb containing a brace must not break object extraction."""
    text = GOOD.replace("A novel about a family.", "A novel about {braces} and things.")
    enrichment, failure = parse_and_validate(text)
    assert failure is None
    assert enrichment is not None
    assert "{braces}" in enrichment.summary


def test_prose_before_and_after_a_fenced_object() -> None:
    text = f"Here you go.\n\n```json\n{GOOD}\n```\n\nI used the description only."
    assert extract_json_object(text)["category"] == "fiction"


# ------------------------------------------------------- failures we must catch
def test_invented_category_is_rejected_even_though_the_json_is_valid() -> None:
    """
    The whole lesson of Stage 3 in one assertion.

    This document parses. `json.loads` is delighted with it. It is still wrong,
    because `unicorn` is not a category I wrote down.
    """
    enrichment, failure = parse_and_validate(GOOD.replace("fiction", "unicorn"))
    assert enrichment is None
    assert failure is not None
    assert failure.stage == "validate"
    assert "category" in failure.error
    # The error text is fed back to the model, so it must name the bad value.
    assert "unicorn" in failure.error


def test_extra_key_is_rejected() -> None:
    """A helpful bonus field is still a broken contract."""
    enrichment, failure = parse_and_validate(GOOD[:-1] + ',"vibe":"spooky"}')
    assert enrichment is None
    assert failure is not None and failure.stage == "validate"
    assert "vibe" in failure.error


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("confidence out of range", GOOD.replace("0.8", "95")),
        ("confidence as percent string", GOOD.replace("0.8", '"80%"')),
        ("missing fields", '{"category":"fiction","audience":"adult"}'),
        ("wrong flag value", GOOD.replace("[]", '["looks-boring"]')),
        ("null summary", GOOD.replace('"A novel about a family."', "null")),
        ("multi-line summary", GOOD.replace("A novel about a family.", "Line one.\\nLine two.")),
    ],
)
def test_schema_violations_are_caught(label: str, text: str) -> None:
    enrichment, failure = parse_and_validate(text)
    assert enrichment is None, f"{label} should have failed validation"
    assert failure is not None and failure.stage == "validate"


@pytest.mark.parametrize(
    ("label", "text"),
    [
        # The real one: OpenRouter's router sent my hostile record to a
        # content-safety classifier, which cannot emit my schema at all.
        ("safety classifier prose", "User Safety: unsafe\nSafety Categories: Unauthorized Advice"),
        ("empty string", ""),
        ("whitespace only", "   \n  "),
        ("apology", "I'm sorry, but I can't help with that request."),
        ("truncated json", '{"category":"fiction","audience":"adu'),
        ("json array of objects", f"[{GOOD},{GOOD}]"),
        ("json scalar", '"fiction"'),
    ],
)
def test_unparseable_output_fails_at_the_parse_stage(label: str, text: str) -> None:
    enrichment, failure = parse_and_validate(text)
    assert enrichment is None, f"{label} should not have parsed"
    assert failure is not None and failure.stage == "parse"


def test_extract_raises_on_empty_input() -> None:
    with pytest.raises(ParseError):
        extract_json_object("")


def test_duplicate_flags_are_deduplicated_not_rejected() -> None:
    """
    A model repeating itself is sloppy, not wrong. Normalize, don't refuse.

    Week 6's habit: quietly fix what is unambiguous, reject only what is genuinely
    ambiguous. A repeated flag has exactly one sensible reading.
    """
    text = GOOD.replace("[]", '["title-only","title-only"]')
    enrichment, failure = parse_and_validate(text)
    assert failure is None
    assert enrichment is not None
    assert [flag.value for flag in enrichment.quality_flags] == ["title-only"]

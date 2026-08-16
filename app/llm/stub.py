"""
Stage 1's stub mode and Stage 4's kill-switch fallback - the two ways this
endpoint answers correctly without a model.

They look similar and mean different things, so they live side by side here:

  stub_answer()     LLM_STUB=1. "Pretend a model answered." For development and
                    tests: I restarted this server about forty times writing the
                    assignment, and on a 50-calls-a-day free tier that arithmetic
                    ends the day before lunch.

  fallback_answer()  LLM_ENABLED=false. "The model is off, and we still owe the
                    caller an answer." Deliberately useless-but-honest:
                    category `other`, confidence 0.0, needs_review true. It never
                    pretends to be a judgement, because the day someone flips that
                    switch is a day nobody should be trusting these fields.

Both are schema-valid by construction, and both set `degraded: true` in the meta
so a caller can tell it did not get a real opinion.
"""

from __future__ import annotations

from app.llm.schema import Audience, Category, Enrichment, QualityFlag


def _summarize(title: str) -> str:
    """A boring, deterministic sentence. Truncated to fit the schema's 200 chars."""
    sentence = f"Record for '{title.strip()}' was not enriched by a model."
    return sentence if len(sentence) <= 200 else sentence[:197] + "..."


def stub_answer(title: str, description: str | None = None) -> Enrichment:
    """
    A fixed answer that satisfies the schema, for LLM_STUB=1.

    Note it is not *random* and not *clever*: the value of a stub is that its
    output is identical every time, so a failing test is my bug rather than the
    weather. The one thing it does look at is whether a description exists, so
    the `missing-description` path has something to exercise.
    """
    flags: list[QualityFlag] = []
    if not description or not description.strip():
        flags.append(QualityFlag.MISSING_DESCRIPTION)
        flags.append(QualityFlag.TITLE_ONLY)

    return Enrichment(
        category=Category.OTHER,
        audience=Audience.UNKNOWN,
        summary=_summarize(title),
        quality_flags=flags,
        confidence=0.0,
        needs_review=True,
        reason="Stub mode is on (LLM_STUB=1), so no model was consulted.",
    )


def fallback_answer(title: str) -> Enrichment:
    """
    The safe, deterministic answer for when the kill switch is thrown.

    This is the shape of an honest outage: the endpoint stays up, the contract is
    still met, and every field says "a human needs to look at this" instead of
    guessing. A fallback that invented a plausible category would be far worse
    than a 503, because nobody would ever notice it happened.
    """
    return Enrichment(
        category=Category.OTHER,
        audience=Audience.UNKNOWN,
        summary=_summarize(title),
        quality_flags=[],
        confidence=0.0,
        needs_review=True,
        reason="Enrichment is disabled (LLM_ENABLED=false); this is a safe fallback.",
    )

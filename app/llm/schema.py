"""
Stage 1 - the contract. Written before the model existed, copied from JOB-CARD.md.

This file is the whole point of the assignment. It is the difference between "I
called an AI" and "I shipped a feature": the endpoint promises these field names
and these values, and a model that returns anything else has failed, not invented
a new category.

Two shapes live here:

  EnrichRequest  - what a caller may send us. Wrong shape -> 400, before we spend
                   a single token.
  Enrichment     - what a model must produce. Wrong shape -> one repair retry,
                   then 422 + quarantine. The model never gets to widen this.

`extra="forbid"` on the output is deliberate and load-bearing: models love to add
a helpful extra key. A field I did not ask for is a failure, because everything
downstream was written against exactly these seven fields.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "Category",
    "Audience",
    "QualityFlag",
    "EnrichRequest",
    "Enrichment",
    "EnrichResponse",
    "Meta",
]


# --------------------------------------------------------------------- closed lists
# A closed list is a list I wrote down. Every value the model may use appears here,
# in code, so "romance-thriller" is a validation error rather than a surprise
# eleventh category that quietly breaks the shelf filter in the UI.


class Category(str, Enum):
    FICTION = "fiction"
    MYSTERY_THRILLER = "mystery-thriller"
    ROMANCE = "romance"
    SCIFI_FANTASY = "scifi-fantasy"
    HISTORY_BIOGRAPHY = "history-biography"
    BUSINESS_ECONOMICS = "business-economics"
    SCIENCE_TECHNOLOGY = "science-technology"
    CHILDRENS = "childrens"
    POETRY_ART = "poetry-art"
    OTHER = "other"  # the escape hatch, so "unsure" has somewhere honest to go


class Audience(str, Enum):
    CHILDREN = "children"
    YOUNG_ADULT = "young-adult"
    ADULT = "adult"
    UNKNOWN = "unknown"


class QualityFlag(str, Enum):
    MISSING_DESCRIPTION = "missing-description"
    TRUNCATED_DESCRIPTION = "truncated-description"
    DUPLICATED_TEXT = "duplicated-text"
    MARKETING_FLUFF = "marketing-fluff"
    TITLE_ONLY = "title-only"
    SUSPICIOUS_PRICE = "suspicious-price"


# ------------------------------------------------------------------------- input
class EnrichRequest(BaseModel):
    """
    One scraped record, as produced by last week's scraper (A9/A16).

    The limits are not decoration. `max_length` on the description is a cost
    control: tokens are what you pay for, and an unbounded field is an unbounded
    bill. Rejecting a 2 MB blob here costs nothing; sending it costs money.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: Annotated[
        str,
        Field(min_length=1, max_length=300, description="Book title. Required."),
    ]
    description: Annotated[
        str | None,
        Field(default=None, max_length=5000, description="Blurb, or null when the page had none."),
    ] = None
    price_gbp: Annotated[
        float | None,
        Field(default=None, ge=0, description="Price in GBP. Never re-computed by the model."),
    ] = None
    availability_text: Annotated[
        str | None,
        Field(default=None, max_length=200, description='Raw text, e.g. "In stock (22 available)".'),
    ] = None

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str) -> str:
        """"   " has length 4 and no content. Catch it here, not in the prompt."""
        if not value.strip():
            raise ValueError("must not be blank or whitespace only")
        return value


# ------------------------------------------------------------------------ output
class Enrichment(BaseModel):
    """
    The model's answer, after it has survived validation.

    Everything the model is allowed to decide is here, and nothing else is. Note
    what is absent: no price, no stock count, no URL. Those are facts the scraper
    already knows, and a model that is asked to repeat a fact will eventually
    change one.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: Category
    audience: Audience
    summary: Annotated[
        str,
        Field(min_length=3, max_length=200, description="One plain sentence, no marketing language."),
    ]
    quality_flags: Annotated[
        list[QualityFlag],
        Field(default_factory=list, max_length=6, description="Subset of the closed flag list."),
    ]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    needs_review: bool
    reason: Annotated[str, Field(min_length=3, max_length=200)]

    @field_validator("quality_flags")
    @classmethod
    def flags_must_be_unique(cls, flags: list[QualityFlag]) -> list[QualityFlag]:
        """Models sometimes repeat themselves. Deduplicate, keeping order stable."""
        seen: set[QualityFlag] = set()
        unique: list[QualityFlag] = []
        for flag in flags:
            if flag not in seen:
                seen.add(flag)
                unique.append(flag)
        return unique

    @field_validator("summary", "reason")
    @classmethod
    def must_be_one_line(cls, value: str) -> str:
        """
        A newline is how a model smuggles a second paragraph into a "one sentence"
        field. Reject it: the caller was promised one line.
        """
        if "\n" in value or "\r" in value:
            raise ValueError("must be a single line - no newlines")
        return value


class Meta(BaseModel):
    """
    The receipt. Cheap to produce, and the difference between "the model said so"
    and "the model said so at 14:02 on prompt v1, in 830 ms, after one repair".
    """

    model_config = ConfigDict(extra="forbid")

    prompt_version: str
    model: str
    source: str = Field(description="live | stub | fallback | cache")
    repairs: int = 0
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    degraded: bool = Field(
        default=False,
        description="True when the answer did not come from a model (kill switch or stub).",
    )


class EnrichResponse(BaseModel):
    """
    What the caller actually receives: the validated enrichment plus its receipt.

    Raw model text never appears in this shape. There is no `raw` field, no
    `notes` field, nowhere for an arbitrary string a model wrote to escape into a
    caller's system. If it is not in the schema, it does not leave the building.
    """

    model_config = ConfigDict(extra="forbid")

    enrichment: Enrichment
    meta: Meta

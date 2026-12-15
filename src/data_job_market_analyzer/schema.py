"""Phase 2, step 1: the shape of the data the LLM must return.

This module only describes data, it does not call the LLM. It is the
"contract" between the extraction step and everything that comes after it
(validation, enrichment, the clustering of Phase 3): every extracted post
has exactly these fields, with these types and these allowed values.

The models are written with Pydantic, for two reasons:

1. Pydantic turns them into a JSON schema that is sent to the LLM
   ("structured output"), so the LLM is forced to answer in this shape.
   The ``description`` of each field is part of that schema: it works as a
   small instruction to the LLM, so it must be clear.
2. When the answer comes back, Pydantic checks it: a wrong type or a value
   outside the allowed list raises an error instead of entering our data.

Plausibility rules that involve several fields (for example "the minimum
salary is below the maximum") are NOT here: they live in ``validate.py``.
"""

from enum import StrEnum

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Allowed values (enums). A StrEnum member is also a plain string, so the
# value saved in the cache and in the parquet files is simply "senior",
# "remote", "year"...
# ---------------------------------------------------------------------------


class Seniority(StrEnum):
    """Seniority level of a role, as stated in the post."""

    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"  # lead, staff, principal, head of, manager


class RemoteType(StrEnum):
    """Work arrangement. Same values as ``hdr_remote_type`` in Phase 1."""

    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    MULTIPLE = "multiple"  # the post offers more than one option


class SalaryPeriod(StrEnum):
    """Time unit of the salary. Needed to compare salaries correctly."""

    YEAR = "year"
    MONTH = "month"
    DAY = "day"
    HOUR = "hour"


# ---------------------------------------------------------------------------
# One extracted post
# ---------------------------------------------------------------------------


class PostExtraction(BaseModel):
    """The fields the LLM extracts from one job post."""

    post_id: int = Field(
        description="The post_id given with the post. Copy it exactly.",
    )

    is_data_role: bool = Field(
        description=(
            "True if the post offers at least one data or AI role: data "
            "scientist, data analyst, data engineer, machine learning or AI "
            "engineer, research scientist in ML, analytics engineer, BI "
            "developer, and similar. False otherwise."
        ),
    )

    role_titles: list[str] = Field(
        default_factory=list,
        description=(
            "Titles of the data or AI roles only, exactly as written in the "
            "post. Empty list if is_data_role is false."
        ),
    )

    skills: list[str] = Field(
        default_factory=list,
        description=(
            "Technical skills, tools, languages, frameworks and methods "
            "needed for the data or AI roles, written exactly as in the post "
            "(do not rename or correct them). Leave out skills that belong "
            "only to other roles of the post. No soft skills, no company "
            "products. Empty list if is_data_role is false."
        ),
    )

    seniority: list[Seniority] = Field(
        default_factory=list,
        description=(
            "Seniority levels of the data roles, only if stated. Empty list "
            "if not stated."
        ),
    )

    remote_type: RemoteType | None = Field(
        default=None,
        description="Work arrangement, or null if the post does not say.",
    )

    country_codes: list[str] = Field(
        default_factory=list,
        description=(
            "ISO 3166-1 alpha-2 codes (for example US, GB, DE) of the "
            "countries where the job is located. Empty list if not stated "
            "or if the job is remote without a country."
        ),
    )

    salary_min: float | None = Field(
        default=None,
        description=(
            "Lowest salary stated, as a plain number (120k -> 120000). "
            "Null if no salary is given."
        ),
    )

    salary_max: float | None = Field(
        default=None,
        description=(
            "Highest salary stated, as a plain number. Same as salary_min "
            "if a single value is given. Null if no salary is given."
        ),
    )

    salary_currency: str | None = Field(
        default=None,
        description="ISO 4217 currency code (USD, EUR, GBP...), or null.",
    )

    salary_period: SalaryPeriod | None = Field(
        default=None,
        description=(
            "Time unit of the salary. Use year when the post gives a yearly "
            "amount or does not say. Null if no salary is given."
        ),
    )


# ---------------------------------------------------------------------------
# One LLM answer = several posts (we send posts in batches)
# ---------------------------------------------------------------------------


class BatchExtraction(BaseModel):
    """The full answer to one request: one PostExtraction per post sent."""

    posts: list[PostExtraction]

"""Step 3 of the pipeline: read the fields of the first line with regex.

Since about 2016 most HN job posts start with a line such as::

    Acme | Senior Data Scientist | Berlin, Germany | Hybrid | Full-time | $120k

The order of the fields is NOT fixed (the role can be the 2nd, 3rd or 4th
field), so we recognise each field from its content, not from its position:

- the first field is the company;
- every other field is tested against simple rules (is it a URL? a salary?
  remote/onsite? a contract type? a visa note? a job title? a seniority?);
- a field that matches no rule is taken as the location.

The values are kept as the original text. Turning salaries into numbers and
locations into countries is done later (Phase 2), with the LLM.

Input: data/processed/candidates.parquet (written by ``clean.py``).
Output: data/processed/candidates_parsed.parquet (same rows, plus the
``hdr_*`` columns; the prefix reminds us that the value comes from regex).

Run it with::

    uv run python -m data_job_market_analyzer.parse_header
"""

import logging
import re
from pathlib import Path

import pandas as pd

from data_job_market_analyzer import config

logger = logging.getLogger(__name__)

# A first line needs at least this many fields to follow the convention.
MIN_FIELDS = 3

FIELD_SEPARATOR = "|"

# One regex per field type. re.IGNORECASE: "REMOTE" and "remote" both match.
URL_PATTERN = re.compile(r"^(https?://|www\.)", re.IGNORECASE)

# "$150k", "€60.000", "£70k", "120k-160k", "100,000". The (?!401) part avoids
# "401k", a US retirement plan that often appears next to the salary.
SALARY_PATTERN = re.compile(
    r"[$€£]\s?\d|\b(?!401)\d{2,3}\s?k\b|\b\d{2,3},\d{3}\b", re.IGNORECASE
)

REMOTE_PATTERN = re.compile(r"\bremote\b", re.IGNORECASE)
HYBRID_PATTERN = re.compile(r"\bhybrid\b", re.IGNORECASE)
ONSITE_PATTERN = re.compile(r"\b(on-?site|in[- ]office|in[- ]person)\b", re.IGNORECASE)

EMPLOYMENT_PATTERN = re.compile(
    r"\b(full[- ]?time|part[- ]?time|contract\w*|intern\w*|freelance|permanent)\b",
    re.IGNORECASE,
)

VISA_PATTERN = re.compile(r"\b(visa|h-?1b|sponsor\w*|relocation)\b", re.IGNORECASE)

ROLE_PATTERN = re.compile(
    r"\b(engineer\w*|scientist\w*|analyst\w*|developer\w*|programmer\w*|"
    r"architect\w*|designer\w*|researcher\w*|manager\w*|lead\w*|head of|"
    r"director\w*|cto|vp|founding|devops|sre|machine learning|data|ml|ai|"
    r"eng|engineering|software|"
    # generic fields such as "Multiple positions" or "Various roles"
    r"positions?|roles?|openings?|multiple|various)\b",
    re.IGNORECASE,
)

SENIORITY_PATTERN = re.compile(
    r"\b(senior|sr\.?|junior|jr\.?|staff|principal|mid[- ]?level|"
    r"intermediate|entry[- ]level)\b",
    re.IGNORECASE,
)

# The names of the columns we add, all empty when the line is not parsed.
HEADER_COLUMNS = [
    "hdr_company",
    "hdr_role",
    "hdr_seniority_text",
    "hdr_location",
    "hdr_remote_text",
    "hdr_remote_type",
    "hdr_employment_type",
    "hdr_salary_text",
    "hdr_visa_text",
    "hdr_url",
]


# ---------------------------------------------------------------------------
# Recognise one field
# ---------------------------------------------------------------------------


def field_type(field: str) -> str:
    """Return the type of one field of the first line.

    The rules are tested in this order and the first one that matches wins.
    The order matters: "Senior Data Engineer" contains "senior" but is a
    role, so the role rule comes before the seniority rule.
    """
    if URL_PATTERN.search(field):
        return "url"
    if SALARY_PATTERN.search(field):
        return "salary"
    if REMOTE_PATTERN.search(field) or HYBRID_PATTERN.search(field):
        return "remote"
    if ONSITE_PATTERN.search(field):
        return "remote"
    if EMPLOYMENT_PATTERN.search(field):
        return "employment_type"
    if VISA_PATTERN.search(field):
        return "visa"
    if ROLE_PATTERN.search(field):
        return "role"
    if SENIORITY_PATTERN.search(field):
        return "seniority"
    return "location"


def remote_type(remote_text: str) -> str:
    """Turn the remote field into one of: remote, hybrid, onsite, multiple.

    - "hybrid" anywhere -> hybrid ("Onsite (hybrid, 2 days)" is hybrid);
    - both remote and onsite -> multiple ("ONSITE or REMOTE");
    - otherwise the only one found.
    Returns an empty string if the text is empty.
    """
    if remote_text == "":
        return ""

    has_remote = REMOTE_PATTERN.search(remote_text) is not None
    has_hybrid = HYBRID_PATTERN.search(remote_text) is not None
    has_onsite = ONSITE_PATTERN.search(remote_text) is not None

    if has_hybrid:
        return "hybrid"
    if has_remote and has_onsite:
        return "multiple"
    if has_remote:
        return "remote"
    if has_onsite:
        return "onsite"
    return ""


# ---------------------------------------------------------------------------
# Parse one first line
# ---------------------------------------------------------------------------


def empty_header() -> dict:
    """Return a dict with every header column set to an empty string."""
    header = {}
    for column in HEADER_COLUMNS:
        header[column] = ""
    return header


def split_fields(first_line: str) -> list[str]:
    """Split the first line on "|" and strip the spaces around each field.

    Empty fields (for example after a final "|") are removed.
    """
    fields = []
    for field in first_line.split(FIELD_SEPARATOR):
        field = field.strip()
        if field != "":
            fields.append(field)
    return fields


def parse_first_line(first_line: str) -> dict:
    """Parse one first line and return the ``hdr_*`` values plus a flag.

    If the line has fewer than MIN_FIELDS fields, it does not follow the
    convention: every value stays empty and ``header_parsed`` is False.
    When two fields have the same type (for example two roles), the first
    one is kept.
    """
    header = empty_header()
    header["header_parsed"] = False

    fields = split_fields(first_line)
    if len(fields) < MIN_FIELDS:
        return header

    header["header_parsed"] = True
    header["hdr_company"] = fields[0]

    # Map each field type to the column that stores it.
    column_for_type = {
        "url": "hdr_url",
        "salary": "hdr_salary_text",
        "remote": "hdr_remote_text",
        "employment_type": "hdr_employment_type",
        "visa": "hdr_visa_text",
        "role": "hdr_role",
        "seniority": "hdr_seniority_text",
        "location": "hdr_location",
    }

    for field in fields[1:]:
        column = column_for_type[field_type(field)]
        if header[column] == "":  # keep the first field of each type
            header[column] = field

    header["hdr_remote_type"] = remote_type(header["hdr_remote_text"])
    return header


# ---------------------------------------------------------------------------
# Whole table
# ---------------------------------------------------------------------------


def add_header_columns(posts: pd.DataFrame) -> pd.DataFrame:
    """Parse the first line of every post and add the result as columns."""
    parsed_rows = []
    for first_line in posts["first_line"]:
        parsed_rows.append(parse_first_line(first_line))

    parsed = pd.DataFrame(parsed_rows, index=posts.index)
    return pd.concat([posts, parsed], axis=1)


def parse_header(in_path: Path, out_path: Path) -> pd.DataFrame:
    """Read the candidates, add the header columns and save the result."""
    candidates = pd.read_parquet(in_path)
    parsed = add_header_columns(candidates)

    number_parsed = int(parsed["header_parsed"].sum())
    logger.info(
        "Parsed the first line of %d of %d posts (%.0f%%)",
        number_parsed,
        len(parsed),
        100 * number_parsed / len(parsed),
    )
    for column in HEADER_COLUMNS:
        number_filled = int((parsed[column] != "").sum())
        logger.info("  %-22s filled in %6d posts", column, number_filled)

    parsed.to_parquet(out_path, index=False)
    logger.info("Wrote %s", out_path)
    return parsed


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parse_header(
        in_path=config.PROCESSED_DIR / "candidates.parquet",
        out_path=config.PROCESSED_DIR / "candidates_parsed.parquet",
    )


if __name__ == "__main__":
    main()

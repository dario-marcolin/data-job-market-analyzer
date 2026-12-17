"""Phase 2, step 3: check the LLM answers before using them.

The LLM answers are already in the right *shape* (``schema.py``), but a
well-shaped answer can still be wrong: a data role without any title, a
country code that does not exist, a salary of 120 per year... This module
applies simple, explicit rules to every extracted post.

Every time a rule changes something, we write one line in a log (post_id,
rule, field, original value, action), so nothing disappears silently and
the data quality page of the app can show how often each rule fired.

Input: data/raw/llm_cache.jsonl (written by ``extract_llm.py``).
Output:
- data/processed/extractions_validated.parquet: one row per post, with the
  cleaned LLM fields and a ``validation_flags`` column (the rules that
  fired for that post);
- data/processed/validation_log.csv: one row per problem found.

Run it with::

    uv run python -m data_job_market_analyzer.validate
"""

import json
import logging
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from data_job_market_analyzer import config
from data_job_market_analyzer.schema import PostExtraction, SalaryPeriod

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reference values
# ---------------------------------------------------------------------------

# ISO 4217 codes of the currencies we expect in HN job posts. A code outside
# this list is most likely a mistake of the LLM ("US$", "K", "EURO"...).
KNOWN_CURRENCIES = {
    "USD", "EUR", "GBP", "CHF", "CAD", "AUD", "NZD",
    "SEK", "NOK", "DKK", "ISK", "PLN", "CZK", "HUF", "RON", "BGN", "UAH",
    "TRY", "ILS", "AED", "INR", "PKR", "BDT", "JPY", "CNY", "HKD", "TWD",
    "KRW", "SGD", "MYR", "THB", "IDR", "PHP", "VND", "BRL", "MXN", "ARS",
    "CLP", "COP", "PEN", "ZAR", "NGN", "KES", "EGP",
}  # fmt: skip

# Other spellings of a currency that the LLM sometimes returns.
CURRENCY_ALIASES = {"RMB": "CNY", "EURO": "EUR", "EUROS": "EUR"}

# Currency of a country, to fill a missing currency when the post gives an
# amount ("120-150k") and exactly one country. Only common countries.
COUNTRY_CURRENCIES = {
    "US": "USD", "CA": "CAD", "GB": "GBP", "AU": "AUD", "NZ": "NZD",
    "CH": "CHF", "SE": "SEK", "NO": "NOK", "DK": "DKK", "PL": "PLN",
    "IN": "INR", "CN": "CNY", "JP": "JPY", "SG": "SGD", "IL": "ILS",
    "DE": "EUR", "FR": "EUR", "NL": "EUR", "ES": "EUR", "IT": "EUR",
    "IE": "EUR", "AT": "EUR", "BE": "EUR", "FI": "EUR", "PT": "EUR",
    "GR": "EUR", "LU": "EUR", "EE": "EUR", "LV": "EUR", "LT": "EUR",
}  # fmt: skip

# Currencies worth about the same as the US dollar (between half and twice).
# For them one set of salary ranges makes sense. For the others (JPY, INR...)
# the numbers are much larger, so we keep the salary but do not check it.
RANGE_CHECKED_CURRENCIES = {"USD", "EUR", "GBP", "CHF", "CAD", "AUD"}

# Plausible (lowest, highest) salary for each period, in the currencies above.
# Outside these ranges the number is most likely misread ("120" instead of
# "120k", a monthly salary marked as yearly...).
SALARY_RANGES = {
    SalaryPeriod.YEAR: (10_000, 1_000_000),
    SalaryPeriod.MONTH: (1_000, 100_000),
    SalaryPeriod.DAY: (50, 5_000),
    SalaryPeriod.HOUR: (5, 500),
}

# Without the country table, we can only check that a code looks like one.
COUNTRY_CODE_PATTERN = re.compile(r"^[A-Z]{2}$")

# ---------------------------------------------------------------------------
# The log of problems
# ---------------------------------------------------------------------------


def add_issue(
    issues: list[dict],
    post_id: int,
    rule: str,
    field: str,
    value: object,
    action: str,
) -> None:
    """Record one problem. ``action`` is one of: fixed, nulled, dropped, kept."""
    issues.append(
        {
            "post_id": post_id,
            "rule": rule,
            "field": field,
            "value": str(value),
            "action": action,
        }
    )


# ---------------------------------------------------------------------------
# Step 1: read the cache
# ---------------------------------------------------------------------------


def read_cache_records(cache_path: Path) -> list[dict]:
    """Read every valid JSON line of the cache (broken lines are skipped)."""
    records = []
    with cache_path.open(encoding="utf-8") as cache_file:
        for line_number, line in enumerate(cache_file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Cache line %d is not valid JSON, skipped", line_number)
    logger.info("Read %d records from %s", len(records), cache_path)
    return records


def keep_latest_records(records: list[dict]) -> list[dict]:
    """Keep one record per post_id: the most recent one.

    A post can appear twice if the extraction was run again. The dates are
    ISO strings, so comparing them as text gives the right order.
    """
    latest_by_id: dict[int, dict] = {}
    for record in records:
        post_id = int(record["post_id"])
        current = latest_by_id.get(post_id)
        if current is None or record["extracted_at"] > current["extracted_at"]:
            latest_by_id[post_id] = record

    duplicate_count = len(records) - len(latest_by_id)
    if duplicate_count:
        logger.info("Dropped %d older duplicates", duplicate_count)
    return list(latest_by_id.values())


# ---------------------------------------------------------------------------
# Step 2: check the schema again
# ---------------------------------------------------------------------------


def parse_extraction(record: dict, issues: list[dict]) -> PostExtraction | None:
    """Turn the 'extraction' part of a record into a PostExtraction.

    The answer was already checked when it was extracted, but the cache is
    a plain text file: it can be edited, or come from an older schema.
    """
    try:
        return PostExtraction.model_validate(record["extraction"])
    except (ValidationError, KeyError) as error:
        add_issue(issues, record["post_id"], "invalid_schema", "*", error, "dropped")
        return None


# ---------------------------------------------------------------------------
# Step 3: light cleaning of the lists
# ---------------------------------------------------------------------------


def unique_in_order(items: list[str]) -> list[str]:
    """Strip spaces, drop empty items and repeated items, keep the order.

    Repeated items are compared without case ("Python" and "python" are
    the same item); the first spelling is kept.
    """
    result = []
    seen = set()
    for item in items:
        item = item.strip()
        if not item or item.lower() in seen:
            continue
        seen.add(item.lower())
        result.append(item)
    return result


def clean_lists(extraction: PostExtraction) -> PostExtraction:
    """Apply ``unique_in_order`` to every list field."""
    country_codes = [code.upper() for code in extraction.country_codes]

    # Seniority values are enums, so they cannot be empty: only repeats.
    seniority = []
    for level in extraction.seniority:
        if level not in seniority:
            seniority.append(level)

    return extraction.model_copy(
        update={
            "role_titles": unique_in_order(extraction.role_titles),
            "skills": unique_in_order(extraction.skills),
            "country_codes": unique_in_order(country_codes),
            "seniority": seniority,
        }
    )


# ---------------------------------------------------------------------------
# Step 4: the rules. Each rule receives one extraction and the issue log,
# and returns the (possibly corrected) extraction.
# ---------------------------------------------------------------------------


def check_data_role(extraction: PostExtraction, issues: list[dict]) -> PostExtraction:
    """A data role must have at least one title, otherwise it is not one.

    The prompt asks for it, but the LLM sometimes answers True for posts
    that only talk about data (for example a backend role in a data
    company) without naming any data role.
    """
    if extraction.is_data_role and not extraction.role_titles:
        add_issue(
            issues,
            extraction.post_id,
            "data_role_without_title",
            "is_data_role",
            True,
            "fixed",
        )
        return extraction.model_copy(update={"is_data_role": False})
    return extraction


def check_country_codes(
    extraction: PostExtraction,
    issues: list[dict],
    valid_codes: set[str] | None,
) -> PostExtraction:
    """Remove country codes that do not exist.

    With the country table (``valid_codes``) we check the real list of ISO
    codes; without it, only the format (two capital letters).
    """
    kept_codes = []
    for code in extraction.country_codes:
        if valid_codes is not None:
            is_valid = code in valid_codes
        else:
            is_valid = COUNTRY_CODE_PATTERN.match(code) is not None

        if is_valid:
            kept_codes.append(code)
        else:
            add_issue(
                issues,
                extraction.post_id,
                "invalid_country_code",
                "country_codes",
                code,
                "dropped",
            )

    return extraction.model_copy(update={"country_codes": kept_codes})


def empty_salary(extraction: PostExtraction) -> PostExtraction:
    """Return the extraction with all four salary fields set to None."""
    return extraction.model_copy(
        update={
            "salary_min": None,
            "salary_max": None,
            "salary_currency": None,
            "salary_period": None,
        }
    )


def has_salary(extraction: PostExtraction) -> bool:
    """True if the LLM found at least one salary amount."""
    return extraction.salary_min is not None or extraction.salary_max is not None


def normalise_currency(currency: str | None) -> str | None:
    """Upper case, no spaces, known aliases replaced ("rmb" -> "CNY")."""
    if currency is None:
        return None
    currency = currency.strip().upper()
    return CURRENCY_ALIASES.get(currency, currency)


def check_salary_without_amount(
    extraction: PostExtraction, issues: list[dict]
) -> PostExtraction:
    """Remove a currency or period that comes without any amount.

    Sometimes the LLM fills the currency or the period ("year") but no
    amount. Alone they mean nothing, and they would make the salary columns
    look half filled, so we clear them.
    """
    if has_salary(extraction):
        return extraction

    has_leftovers = (
        extraction.salary_currency is not None or extraction.salary_period is not None
    )
    if not has_leftovers:
        return extraction

    add_issue(
        issues,
        extraction.post_id,
        "salary_without_amount",
        "salary_min",
        None,
        "nulled",
    )
    return empty_salary(extraction)


def check_salary_currency(
    extraction: PostExtraction, issues: list[dict]
) -> PostExtraction:
    """Make sure every salary has a known currency, or remove it.

    Many posts write an amount without a symbol ("90-130k"), and the LLM is
    told not to guess. When the post names exactly one country, we fill the
    currency of that country and note it. Otherwise, a salary without a
    known currency cannot be compared, so it is removed.
    """
    if not has_salary(extraction):
        return extraction

    currency = normalise_currency(extraction.salary_currency)

    only_one_country = len(extraction.country_codes) == 1
    if currency is None and only_one_country:
        country = extraction.country_codes[0]
        currency = COUNTRY_CURRENCIES.get(country)
        if currency is not None:
            add_issue(
                issues,
                extraction.post_id,
                "currency_from_country",
                "salary_currency",
                country,
                "fixed",
            )

    if currency not in KNOWN_CURRENCIES:
        add_issue(
            issues,
            extraction.post_id,
            "unknown_currency",
            "salary_currency",
            extraction.salary_currency,
            "nulled",
        )
        return empty_salary(extraction)

    return extraction.model_copy(update={"salary_currency": currency})


def check_salary_bounds(
    extraction: PostExtraction, issues: list[dict]
) -> PostExtraction:
    """Complete a single value, swap min and max if needed, set the period."""
    if not has_salary(extraction):
        return extraction

    salary_min = extraction.salary_min
    salary_max = extraction.salary_max

    # Only one value: it is both the minimum and the maximum.
    if salary_min is None:
        salary_min = salary_max
    if salary_max is None:
        salary_max = salary_min

    if salary_min > salary_max:
        add_issue(
            issues,
            extraction.post_id,
            "salary_min_above_max",
            "salary_min",
            f"{salary_min} > {salary_max}",
            "fixed",
        )
        salary_min, salary_max = salary_max, salary_min

    # The prompt says "year when the post does not say"; if the LLM still
    # left it empty, we apply the same default and note it.
    period = extraction.salary_period
    if period is None:
        add_issue(
            issues,
            extraction.post_id,
            "salary_without_period",
            "salary_period",
            None,
            "fixed",
        )
        period = SalaryPeriod.YEAR

    return extraction.model_copy(
        update={
            "salary_min": salary_min,
            "salary_max": salary_max,
            "salary_period": period,
        }
    )


def check_salary_range(
    extraction: PostExtraction, issues: list[dict]
) -> PostExtraction:
    """Remove salaries that are not plausible for their period.

    Runs after ``check_salary_bounds``, so min, max and period are all set.
    """
    if not has_salary(extraction):
        return extraction

    if extraction.salary_currency not in RANGE_CHECKED_CURRENCIES:
        add_issue(
            issues,
            extraction.post_id,
            "salary_range_not_checked",
            "salary_currency",
            extraction.salary_currency,
            "kept",
        )
        return extraction

    lowest, highest = SALARY_RANGES[extraction.salary_period]
    min_is_plausible = lowest <= extraction.salary_min <= highest
    max_is_plausible = lowest <= extraction.salary_max <= highest

    if min_is_plausible and max_is_plausible:
        return extraction

    add_issue(
        issues,
        extraction.post_id,
        "salary_out_of_range",
        "salary_min/max",
        f"{extraction.salary_min}-{extraction.salary_max} "
        f"{extraction.salary_currency}/{extraction.salary_period}",
        "nulled",
    )
    return empty_salary(extraction)


def apply_rules(
    extraction: PostExtraction,
    issues: list[dict],
    valid_country_codes: set[str] | None,
) -> PostExtraction:
    """Run every rule, in order, on one extraction.

    The order matters: the countries are checked before the salary (the
    currency can be taken from the country); then leftovers without an
    amount, then the currency (no currency,
    no salary), then min/max/period, and only then the range check.
    """
    extraction = clean_lists(extraction)
    extraction = check_data_role(extraction, issues)
    extraction = check_country_codes(extraction, issues, valid_country_codes)
    extraction = check_salary_without_amount(extraction, issues)
    extraction = check_salary_currency(extraction, issues)
    extraction = check_salary_bounds(extraction, issues)
    extraction = check_salary_range(extraction, issues)
    return extraction


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------


def load_valid_country_codes(countries_path: Path) -> set[str] | None:
    """Read the ISO codes of the country table, or None if it is missing."""
    if not countries_path.exists():
        logger.warning(
            "%s not found: country codes are only checked for their format",
            countries_path,
        )
        return None
    countries = pd.read_csv(countries_path, keep_default_na=False)
    # keep_default_na=False: "NA" is Namibia, not a missing value.
    return set(countries["alpha-2"])


def make_row(record: dict, extraction: PostExtraction, flags: list[str]) -> dict:
    """One output row: the cleaned fields, where they come from, the flags."""
    row = extraction.model_dump(mode="json")
    row["model"] = record["model"]
    row["prompt_version"] = record["prompt_version"]
    row["validation_flags"] = flags
    return row


def validate(
    cache_path: Path, out_path: Path, log_path: Path, countries_path: Path
) -> pd.DataFrame:
    """Validate the whole cache and write the table and the log."""
    records = keep_latest_records(read_cache_records(cache_path))
    valid_country_codes = load_valid_country_codes(countries_path)

    issues: list[dict] = []
    rows = []
    for record in records:
        extraction = parse_extraction(record, issues)
        if extraction is None:
            continue

        issue_count_before = len(issues)
        extraction = apply_rules(extraction, issues, valid_country_codes)

        # The rules that fired for this post are the issues added just now.
        flags = [issue["rule"] for issue in issues[issue_count_before:]]
        rows.append(make_row(record, extraction, flags))

    validated = pd.DataFrame(rows)
    issue_log = pd.DataFrame(
        issues, columns=["post_id", "rule", "field", "value", "action"]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_parquet(out_path, index=False)
    issue_log.to_csv(log_path, index=False)

    logger.info("Validated %d posts -> %s", len(validated), out_path)
    rule_counts = Counter(issue_log["rule"])
    for rule, count in rule_counts.most_common():
        logger.info("  %-26s %d", rule, count)
    logger.info("Issue log -> %s", log_path)
    return validated


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    validate(
        cache_path=config.LLM_CACHE_PATH,
        out_path=config.PROCESSED_DIR / "extractions_validated.parquet",
        log_path=config.PROCESSED_DIR / "validation_log.csv",
        countries_path=config.REFERENCE_DIR / "countries.csv",
    )


if __name__ == "__main__":
    main()

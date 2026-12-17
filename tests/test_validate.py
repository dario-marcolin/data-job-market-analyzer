"""Tests for validate.py, one small hand-written example per rule."""

import json

import pandas as pd

from data_job_market_analyzer.schema import PostExtraction, SalaryPeriod, Seniority
from data_job_market_analyzer.validate import (
    apply_rules,
    check_country_codes,
    check_data_role,
    check_salary_bounds,
    check_salary_currency,
    check_salary_range,
    check_salary_without_amount,
    clean_lists,
    keep_latest_records,
    unique_in_order,
    validate,
)


def make_extraction(**fields) -> PostExtraction:
    """A valid data-role extraction; ``fields`` override the defaults."""
    values = {
        "post_id": 1,
        "is_data_role": True,
        "role_titles": ["Data Scientist"],
    }
    values.update(fields)
    return PostExtraction(**values)


# --- cleaning --------------------------------------------------------------


def test_unique_in_order_strips_and_drops_repeats_ignoring_case():
    items = [" Python", "SQL", "python", "", "Spark "]
    assert unique_in_order(items) == ["Python", "SQL", "Spark"]


def test_clean_lists_uppercases_countries_and_dedupes_seniority():
    extraction = make_extraction(
        country_codes=["us", "US"],
        seniority=[Seniority.SENIOR, Seniority.SENIOR, Seniority.LEAD],
    )
    cleaned = clean_lists(extraction)
    assert cleaned.country_codes == ["US"]
    assert cleaned.seniority == [Seniority.SENIOR, Seniority.LEAD]


def test_keep_latest_records_keeps_the_most_recent_line():
    old = {"post_id": 1, "extracted_at": "2026-12-15T10:00:00+00:00", "n": "old"}
    new = {"post_id": 1, "extracted_at": "2026-12-15T11:00:00+00:00", "n": "new"}
    assert keep_latest_records([new, old]) == [new]


# --- data role -------------------------------------------------------------


def test_data_role_without_title_becomes_non_data():
    issues = []
    result = check_data_role(make_extraction(role_titles=[]), issues)
    assert result.is_data_role is False
    assert issues[0]["rule"] == "data_role_without_title"


def test_data_role_with_title_is_unchanged():
    issues = []
    result = check_data_role(make_extraction(), issues)
    assert result.is_data_role is True
    assert issues == []


# --- countries -------------------------------------------------------------


def test_country_codes_checked_against_the_table():
    issues = []
    extraction = make_extraction(country_codes=["US", "XX"])
    result = check_country_codes(extraction, issues, valid_codes={"US", "DE"})
    assert result.country_codes == ["US"]
    assert issues[0]["value"] == "XX"


def test_country_codes_without_table_only_check_the_format():
    issues = []
    extraction = make_extraction(country_codes=["US", "USA", "XX"])
    result = check_country_codes(extraction, issues, valid_codes=None)
    assert result.country_codes == ["US", "XX"]


# --- salary ----------------------------------------------------------------


def test_salary_with_unknown_currency_is_removed():
    issues = []
    extraction = make_extraction(salary_min=100_000, salary_currency="US$")
    result = check_salary_currency(extraction, issues)
    assert result.salary_min is None
    assert result.salary_currency is None
    assert issues[0]["action"] == "nulled"


def test_salary_without_currency_and_country_is_removed():
    issues = []
    result = check_salary_currency(make_extraction(salary_min=100_000), issues)
    assert result.salary_min is None


def test_missing_currency_is_taken_from_the_only_country():
    issues = []
    extraction = make_extraction(salary_min=100_000, country_codes=["CA"])
    result = check_salary_currency(extraction, issues)
    assert result.salary_currency == "CAD"
    assert issues[0]["rule"] == "currency_from_country"


def test_missing_currency_with_two_countries_is_removed():
    issues = []
    extraction = make_extraction(salary_min=100_000, country_codes=["US", "CA"])
    result = check_salary_currency(extraction, issues)
    assert result.salary_min is None


def test_currency_alias_is_replaced():
    issues = []
    extraction = make_extraction(salary_min=300_000, salary_currency="rmb")
    result = check_salary_currency(extraction, issues)
    assert result.salary_currency == "CNY"
    assert issues == []


def test_post_without_salary_is_not_flagged():
    issues = []
    extraction = make_extraction()
    extraction = check_salary_currency(extraction, issues)
    extraction = check_salary_bounds(extraction, issues)
    extraction = check_salary_range(extraction, issues)
    assert issues == []


def test_period_and_currency_without_amount_are_removed():
    issues = []
    extraction = make_extraction(salary_currency="EUR", salary_period="year")
    result = check_salary_without_amount(extraction, issues)
    assert result.salary_currency is None
    assert result.salary_period is None
    assert issues[0]["rule"] == "salary_without_amount"


def test_single_salary_value_is_used_as_min_and_max():
    issues = []
    extraction = make_extraction(
        salary_max=90_000, salary_currency="EUR", salary_period=SalaryPeriod.YEAR
    )
    result = check_salary_bounds(extraction, issues)
    assert (result.salary_min, result.salary_max) == (90_000, 90_000)
    assert issues == []


def test_salary_min_above_max_is_swapped():
    issues = []
    extraction = make_extraction(
        salary_min=150_000,
        salary_max=120_000,
        salary_currency="USD",
        salary_period=SalaryPeriod.YEAR,
    )
    result = check_salary_bounds(extraction, issues)
    assert (result.salary_min, result.salary_max) == (120_000, 150_000)
    assert issues[0]["rule"] == "salary_min_above_max"


def test_salary_without_period_defaults_to_year():
    issues = []
    extraction = make_extraction(salary_min=100_000, salary_currency="USD")
    result = check_salary_bounds(extraction, issues)
    assert result.salary_period == SalaryPeriod.YEAR
    assert issues[0]["rule"] == "salary_without_period"


def test_yearly_salary_of_120_is_out_of_range():
    issues = []
    extraction = make_extraction(
        salary_min=120,
        salary_max=160,
        salary_currency="USD",
        salary_period=SalaryPeriod.YEAR,
    )
    result = check_salary_range(extraction, issues)
    assert result.salary_min is None
    assert issues[0]["rule"] == "salary_out_of_range"


def test_hourly_salary_of_80_is_plausible():
    issues = []
    extraction = make_extraction(
        salary_min=80,
        salary_max=80,
        salary_currency="USD",
        salary_period=SalaryPeriod.HOUR,
    )
    result = check_salary_range(extraction, issues)
    assert result.salary_min == 80
    assert issues == []


def test_salary_in_other_currency_is_kept_but_flagged():
    issues = []
    extraction = make_extraction(
        salary_min=3_000_000,
        salary_max=4_000_000,
        salary_currency="INR",
        salary_period=SalaryPeriod.YEAR,
    )
    result = check_salary_range(extraction, issues)
    assert result.salary_min == 3_000_000
    assert issues[0]["action"] == "kept"


def test_apply_rules_fixes_bounds_before_checking_the_range():
    # min and max swapped AND no period: after the fixes the salary is a
    # plausible yearly range, so it must not be removed.
    issues = []
    extraction = make_extraction(
        salary_min=150_000, salary_max=120_000, salary_currency="usd"
    )
    result = apply_rules(extraction, issues, valid_country_codes=None)
    assert (result.salary_min, result.salary_max) == (120_000, 150_000)
    assert result.salary_currency == "USD"


# --- whole file ------------------------------------------------------------


def test_validate_writes_table_and_log(tmp_path):
    good = make_extraction(post_id=1, country_codes=["DE"])
    no_title = make_extraction(post_id=2, role_titles=[])
    lines = []
    for extraction in (good, no_title):
        record = {
            "post_id": extraction.post_id,
            "model": "test-model",
            "prompt_version": "v3",
            "extracted_at": "2026-12-15T10:00:00+00:00",
            "extraction": extraction.model_dump(mode="json"),
        }
        lines.append(json.dumps(record))
    lines.append('{"post_id": 3, "broken')  # a line cut by a crash

    cache_path = tmp_path / "cache.jsonl"
    cache_path.write_text("\n".join(lines) + "\n")

    validated = validate(
        cache_path=cache_path,
        out_path=tmp_path / "validated.parquet",
        log_path=tmp_path / "log.csv",
        countries_path=tmp_path / "missing.csv",
    )

    assert list(validated["post_id"]) == [1, 2]
    assert list(validated["is_data_role"]) == [True, False]
    assert list(validated.loc[1, "validation_flags"]) == ["data_role_without_title"]

    log = pd.read_csv(tmp_path / "log.csv")
    assert list(log["rule"]) == ["data_role_without_title"]

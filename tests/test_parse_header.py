"""Tests for parse_header.py, on real-looking first lines."""

import pandas as pd
import pytest

from data_job_market_analyzer.parse_header import (
    add_header_columns,
    field_type,
    parse_first_line,
    remote_type,
    split_fields,
)


def test_split_fields_strips_spaces_and_drops_empty_fields():
    assert split_fields(" Acme |  Berlin | ONSITE | ") == ["Acme", "Berlin", "ONSITE"]


@pytest.mark.parametrize(
    ("field", "expected_type"),
    [
        ("https://acme.com/jobs", "url"),
        ("$120k - $160k", "salary"),
        ("€60.000 + equity", "salary"),
        ("REMOTE (US/EU)", "remote"),
        ("Onsite", "remote"),
        ("Hybrid - 2 days in office", "remote"),
        ("Full-time", "employment_type"),
        ("VISA", "visa"),
        ("Senior Data Scientist", "role"),
        ("Multiple positions", "role"),
        ("Senior", "seniority"),
        ("San Francisco, CA", "location"),
        ("401k matching", "location"),  # 401k is not a salary
    ],
)
def test_field_type(field, expected_type):
    assert field_type(field) == expected_type


@pytest.mark.parametrize(
    ("remote_text", "expected"),
    [
        ("REMOTE", "remote"),
        ("ONSITE", "onsite"),
        ("Onsite (hybrid, 2 days)", "hybrid"),
        ("ONSITE or REMOTE", "multiple"),
        ("", ""),
    ],
)
def test_remote_type(remote_text, expected):
    assert remote_type(remote_text) == expected


def test_parse_first_line_on_a_standard_header():
    line = (
        "Acme | Senior Data Scientist | Berlin, Germany | Hybrid | "
        "Full-time | €80k-95k | https://acme.com/jobs"
    )
    header = parse_first_line(line)

    assert header["header_parsed"] is True
    assert header["hdr_company"] == "Acme"
    assert header["hdr_role"] == "Senior Data Scientist"
    assert header["hdr_location"] == "Berlin, Germany"
    assert header["hdr_remote_type"] == "hybrid"
    assert header["hdr_employment_type"] == "Full-time"
    assert header["hdr_salary_text"] == "€80k-95k"
    assert header["hdr_url"] == "https://acme.com/jobs"


def test_parse_first_line_works_when_fields_are_in_another_order():
    line = "Acme | Berlin | ONSITE | Data Engineer"
    header = parse_first_line(line)

    assert header["hdr_role"] == "Data Engineer"
    assert header["hdr_location"] == "Berlin"
    assert header["hdr_remote_type"] == "onsite"


def test_parse_first_line_keeps_the_first_field_of_each_type():
    header = parse_first_line("Acme | Data Engineer | ML Engineer | Berlin")
    assert header["hdr_role"] == "Data Engineer"


def test_parse_first_line_rejects_lines_without_the_convention():
    header = parse_first_line("San Francisco, CA - Acme is hiring")

    assert header["header_parsed"] is False
    assert header["hdr_company"] == ""
    assert header["hdr_role"] == ""


def test_add_header_columns_keeps_rows_and_adds_columns():
    posts = pd.DataFrame(
        {"first_line": ["Acme | Data Engineer | Berlin", "Just a city"]},
        index=[10, 20],
    )
    result = add_header_columns(posts)

    assert len(result) == 2
    assert list(result.index) == [10, 20]
    assert list(result["header_parsed"]) == [True, False]

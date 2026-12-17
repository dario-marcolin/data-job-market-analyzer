"""Tests for enrich.py, on two tiny hand-written tables."""

import pandas as pd

from data_job_market_analyzer.enrich import (
    choose_remote_type,
    country_names,
    enrich,
)


def test_remote_type_prefers_the_llm():
    assert choose_remote_type("remote", "onsite") == ("remote", "llm")


def test_remote_type_falls_back_to_the_regex():
    assert choose_remote_type(None, "hybrid") == ("hybrid", "regex")


def test_remote_type_empty_when_nobody_found_it():
    assert choose_remote_type(None, "") == (None, None)


def test_country_names_groups_the_tail_as_other_once():
    assert country_names(["US", "BR", "AR"]) == ["United States", "Other"]


def make_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "post_id": [1, 2, 3],
            "thread_month": ["2019-01", "2019-01", "2024-05"],
            "posted_at": pd.to_datetime(["2019-01-02"] * 2 + ["2024-05-01"], utc=True),
            "hdr_company": ["Acme", "", "Initech"],
            "hdr_remote_type": ["onsite", "", "remote"],
        }
    )


def make_extractions() -> pd.DataFrame:
    """Post 1: data role with salary in USD. Post 2: not a data role.
    Post 3 is missing (no LLM answer)."""
    return pd.DataFrame(
        {
            "post_id": [1, 2],
            "is_data_role": [True, False],
            "role_titles": [["Data Scientist"], []],
            "skills": [["Python", "SQL"], []],
            "seniority": [["senior"], []],
            "remote_type": [None, "remote"],
            "country_codes": [["US", "BR"], []],
            "salary_min": [120_000.0, None],
            "salary_max": [150_000.0, None],
            "salary_currency": ["USD", None],
            "salary_period": ["year", None],
            "model": ["test-model", "test-model"],
            "prompt_version": ["v3", "v3"],
            "validation_flags": [[], []],
        }
    )


def test_enrich_builds_both_tables(tmp_path):
    candidates_path = tmp_path / "candidates.parquet"
    extractions_path = tmp_path / "extractions.parquet"
    make_candidates().to_parquet(candidates_path)
    make_extractions().to_parquet(extractions_path)

    posts, post_skills = enrich(
        candidates_path,
        extractions_path,
        tmp_path / "posts.parquet",
        tmp_path / "post_skills.parquet",
    )

    # Only data roles are kept: post 2 is not one, post 3 has no LLM answer.
    assert list(posts["post_id"]) == [1]

    first = posts.iloc[0]
    assert first["company"] == "Acme"
    assert (first["remote_type"], first["remote_type_source"]) == ("onsite", "regex")
    assert list(first["country_names"]) == ["United States", "Other"]
    assert first["usd_salary_min"] == 120_000
    assert first["skill_count"] == 2
    assert first["year"] == 2019

    # One row per skill, data roles only.
    assert list(post_skills["post_id"]) == [1, 1]
    assert list(post_skills["skill_raw"]) == ["Python", "SQL"]


def test_empty_company_becomes_missing():
    from data_job_market_analyzer.enrich import add_company

    posts = pd.DataFrame({"hdr_company": ["Acme", " ", ""]})
    result = add_company(posts)
    assert result.loc[0, "company"] == "Acme"
    assert result["company"].iloc[1:].isna().all()
    assert result["company_source"].iloc[1:].isna().all()

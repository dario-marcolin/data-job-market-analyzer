"""Tests for the Phase 4 step that applies the reference tables."""

import pandas as pd
import pytest

from data_job_market_analyzer.normalize import (
    add_canonical_skills,
    add_role_families,
    families_of_one_post,
    family_from_rules,
    only_other_share,
    skill_coverage,
)


def make_dictionary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "skill_variant": ["apache spark", "python 3", "python"],
            "skill_canonical": ["spark", "python", "python"],
            "category": ["data tool", "language", "language"],
        }
    )


def make_families() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "role_title": ["data engineer", "ml engineer", "software engineer"],
            "role_family": ["Data Engineer", "ML Engineer", "Other"],
        }
    )


def make_post_skills() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "post_id": [1, 1, 2],
            "skill_raw": ["Apache Spark", "Python 3", "Luigi"],
        }
    )


def make_posts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "post_id": [1, 2, 3, 4],
            "role_titles": [
                ["ML Engineer", "Data Engineer"],
                ["Data Engineer", "Software Engineer"],
                ["Software Engineer"],
                ["Quantum Plumber"],
            ],
        }
    )


def test_canonical_skills_are_mapped_and_unknown_skills_stay_missing():
    result = add_canonical_skills(make_post_skills(), make_dictionary())

    assert result["skill_canonical"].tolist()[:2] == ["spark", "python"]
    assert pd.isna(result["skill_canonical"].iloc[2])
    assert skill_coverage(result) == pytest.approx(2 / 3)


def test_canonical_skills_twice_gives_the_same_table():
    once = add_canonical_skills(make_post_skills(), make_dictionary())
    twice = add_canonical_skills(once, make_dictionary())

    pd.testing.assert_frame_equal(once, twice)


def test_other_is_dropped_when_a_data_family_exists():
    titles = pd.Series(["Other", "Data Engineer", "Data Engineer"])
    assert families_of_one_post(titles) == ["Data Engineer"]


def test_other_is_kept_when_it_is_the_only_family():
    assert families_of_one_post(pd.Series(["Other", "Other"])) == ["Other"]


def test_role_families_per_post():
    result = add_role_families(make_posts(), make_families())
    families = dict(zip(result["post_id"], result["role_families"]))

    assert families[1] == ["Data Engineer", "ML Engineer"]
    assert families[2] == ["Data Engineer"]
    assert families[3] == ["Other"]
    assert families[4] == ["Other"]  # title not in the table
    assert only_other_share(result) == 0.5


def test_role_families_twice_gives_the_same_column():
    once = add_role_families(make_posts(), make_families())
    twice = add_role_families(once, make_families())

    assert twice["role_families"].tolist() == once["role_families"].tolist()
    assert list(twice.columns) == list(once.columns)


def test_keyword_rules_give_a_family_to_unknown_titles():
    assert family_from_rules("entry level data analyst") == "Data Analyst"
    assert family_from_rules("quantum plumber") == "Other"


def test_table_wins_over_rules_for_known_titles():
    posts = pd.DataFrame(
        {
            "post_id": [1, 2],
            "role_titles": [["Software Engineer"], ["Sr. Business Intelligence Analyst"]],
        }
    )
    result = add_role_families(posts, make_families())
    families = dict(zip(result["post_id"], result["role_families"]))

    assert families[1] == ["Other"]  # in the table as Other: no rule applied
    assert families[2] == ["Data Analyst"]  # not in the table: rule applied

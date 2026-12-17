"""Tests for clean.py, on small hand-written examples."""

import json

import pandas as pd

from data_job_market_analyzer.clean import (
    ROLE_PATTERN,
    drop_deleted_posts,
    drop_duplicates_within_month,
    drop_non_job_posts,
    find_keywords,
    flag_data_candidates,
    get_first_line,
    html_to_text,
    load_top_level_posts,
)

# ---------------------------------------------------------------------------
# html_to_text
# ---------------------------------------------------------------------------


def test_html_to_text_turns_paragraphs_into_new_lines():
    raw_html = "Acme | Data Scientist | Berlin<p>We use Python.<p>Apply now."
    expected = "Acme | Data Scientist | Berlin\nWe use Python.\nApply now."
    assert html_to_text(raw_html) == expected


def test_html_to_text_decodes_html_entities():
    raw_html = "Remote (US&#x2F;Canada) &amp; it&#x27;s fun"
    assert html_to_text(raw_html) == "Remote (US/Canada) & it's fun"


def test_html_to_text_replaces_links_with_their_full_url():
    raw_html = (
        'Apply at <a href="https:&#x2F;&#x2F;acme.com&#x2F;jobs&#x2F;123" '
        'rel="nofollow">https://acme.com/jo...</a>'
    )
    assert html_to_text(raw_html) == "Apply at https://acme.com/jobs/123"


def test_html_to_text_collapses_spaces_and_removes_empty_lines():
    raw_html = "Acme   |   Berlin<p><p>   Python  and  SQL  "
    assert html_to_text(raw_html) == "Acme | Berlin\nPython and SQL"


def test_get_first_line():
    assert get_first_line("Acme | Berlin\nWe use Python.") == "Acme | Berlin"


# ---------------------------------------------------------------------------
# Loading and filtering steps
# ---------------------------------------------------------------------------


def make_posts(rows: list[dict]) -> pd.DataFrame:
    """Build a small posts table with the columns the steps need."""
    posts = pd.DataFrame(rows)
    posts["posted_at"] = pd.to_datetime(posts["posted_at"], utc=True)
    return posts


def test_load_top_level_posts_ignores_replies(tmp_path, monkeypatch):
    thread = {
        "id": 100,
        "children": [
            {
                "id": 1,
                "author": "acme",
                "created_at": "2020-01-01T10:00:00Z",
                "text": "Acme | Data Engineer",
                "children": [{"id": 2, "author": "bob", "text": "Visa?"}],
            }
        ],
    }
    (tmp_path / "2020-01.json").write_text(json.dumps(thread), encoding="utf-8")
    monkeypatch.setattr("data_job_market_analyzer.config.FIRST_MONTH", "2012-01")
    monkeypatch.setattr("data_job_market_analyzer.config.LAST_MONTH", "2026-11")

    posts = load_top_level_posts(tmp_path)

    assert list(posts["post_id"]) == [1]  # the reply (id 2) is not a post
    assert posts.loc[0, "thread_month"] == "2020-01"
    assert posts.loc[0, "thread_id"] == 100


def test_drop_deleted_posts_removes_rows_without_text_or_author():
    posts = make_posts(
        [
            {"post_id": 1, "author": "a", "raw_html": "ok", "posted_at": "2020-01-01"},
            {"post_id": 2, "author": None, "raw_html": None, "posted_at": "2020-01-01"},
        ]
    )
    assert list(drop_deleted_posts(posts)["post_id"]) == [1]


def test_drop_non_job_posts_removes_short_texts():
    long_text = "Acme | Data Scientist | Berlin\n" + "We hire. " * 20
    posts = make_posts(
        [
            {"post_id": 1, "clean_text": long_text, "posted_at": "2020-01-01"},
            {"post_id": 2, "clean_text": "[flagged]", "posted_at": "2020-01-01"},
        ]
    )
    assert list(drop_non_job_posts(posts)["post_id"]) == [1]


def test_drop_duplicates_within_month_keeps_first_and_other_months():
    posts = make_posts(
        [
            {
                "post_id": 2,
                "thread_month": "2020-01",
                "clean_text": "same",
                "posted_at": "2020-01-02",
            },
            {
                "post_id": 1,
                "thread_month": "2020-01",
                "clean_text": "same",
                "posted_at": "2020-01-01",
            },
            {
                "post_id": 3,
                "thread_month": "2020-02",
                "clean_text": "same",
                "posted_at": "2020-02-01",
            },
        ]
    )
    result = drop_duplicates_within_month(posts)
    # post 1 is the first in January; post 3 is in another month, so it stays
    assert sorted(result["post_id"]) == [1, 3]


# ---------------------------------------------------------------------------
# Keyword pre-filter
# ---------------------------------------------------------------------------


def test_find_keywords_is_case_insensitive_and_unique():
    text = "Data Scientist wanted. Our data scientist team..."
    assert find_keywords(ROLE_PATTERN, text) == "data scientist"


def test_find_keywords_returns_empty_string_when_nothing_matches():
    assert find_keywords(ROLE_PATTERN, "Frontend developer, React") == ""


def test_flag_data_candidates_strong_weak_and_no_signal():
    posts = pd.DataFrame(
        {
            "clean_text": [
                "Acme | Senior Data Engineer | Berlin\nSpark and SQL.",
                "Beta | Backend Engineer\nWe build machine learning tools.",
                "Gamma | Frontend Engineer\nReact and CSS.",
            ]
        }
    )
    flagged = flag_data_candidates(posts)

    assert list(flagged["has_role_keyword"]) == [True, False, False]
    assert list(flagged["has_topic_keyword"]) == [False, True, False]
    assert list(flagged["match_in_first_line"]) == [True, False, False]
    assert list(flagged["is_data_candidate"]) == [True, True, False]

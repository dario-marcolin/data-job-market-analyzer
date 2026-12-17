"""Tests for the small pure functions of collect.py (no network calls)."""

from data_job_market_analyzer.collect import (
    Thread,
    is_hiring_thread,
    keep_one_thread_per_month,
    month_from_title,
)


def test_month_from_title_reads_the_month_in_parentheses():
    title = "Ask HN: Who is hiring? (December 2026)"
    assert month_from_title(title, created_at_i=0) == "2026-12"


def test_month_from_title_falls_back_to_the_creation_date():
    # 1 May 2015 00:00 UTC
    assert month_from_title("Ask HN: Who is hiring?", 1430438400) == "2015-05"


def test_is_hiring_thread_ignores_upper_and_lower_case():
    assert is_hiring_thread("Ask HN: Who is Hiring? (April 2012)")
    assert is_hiring_thread("Ask HN: Who is hiring? (April 2015)")


def test_is_hiring_thread_rejects_the_other_monthly_threads():
    assert not is_hiring_thread("Ask HN: Who wants to be hired? (April 2015)")
    assert not is_hiring_thread("Ask HN: Freelancer? Seeking freelancer? (2015)")


def test_keep_one_thread_per_month_keeps_the_bigger_thread_and_sorts():
    small = Thread(story_id=1, title="a", month="2020-01", num_comments=10)
    big = Thread(story_id=2, title="b", month="2020-01", num_comments=500)
    older = Thread(story_id=3, title="c", month="2019-12", num_comments=300)

    result = keep_one_thread_per_month([small, big, older])

    assert result == [older, big]

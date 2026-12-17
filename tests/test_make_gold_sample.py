"""Tests for make_gold_sample.py, on a tiny fake candidates table."""

import pandas as pd

from data_job_market_analyzer.make_gold_sample import (
    LABEL_COLUMNS,
    make_gold_sample,
    sample_per_year,
)


def make_posts() -> pd.DataFrame:
    """10 posts in 2015, 2 posts in 2016."""
    months = ["2015-01"] * 10 + ["2016-03"] * 2
    return pd.DataFrame(
        {
            "post_id": range(len(months)),
            "thread_month": months,
            "clean_text": ["Acme | Data Scientist | Berlin"] * len(months),
        }
    )


def test_sample_per_year_takes_the_same_number_from_each_year():
    sample = sample_per_year(make_posts(), posts_per_year=3, seed=1)
    counts = sample["thread_month"].str[:4].value_counts()
    assert counts["2015"] == 3
    assert counts["2016"] == 2  # a small year gives all its posts


def test_sample_per_year_is_reproducible():
    first = sample_per_year(make_posts(), posts_per_year=3, seed=1)
    second = sample_per_year(make_posts(), posts_per_year=3, seed=1)
    assert list(first["post_id"]) == list(second["post_id"])


def test_make_gold_sample_writes_empty_label_columns(tmp_path):
    candidates_path = tmp_path / "candidates.parquet"
    make_posts().to_parquet(candidates_path)
    out_path = tmp_path / "gold.csv"

    make_gold_sample(candidates_path, out_path, force=False)

    gold = pd.read_csv(out_path, keep_default_na=False)
    assert list(gold.columns) == ["post_id", "thread_month", "text", *LABEL_COLUMNS]
    assert (gold["skills"] == "").all()


def test_make_gold_sample_never_overwrites_labels(tmp_path):
    candidates_path = tmp_path / "candidates.parquet"
    make_posts().to_parquet(candidates_path)
    out_path = tmp_path / "gold.csv"
    out_path.write_text("my labels")

    make_gold_sample(candidates_path, out_path, force=False)

    assert out_path.read_text() == "my labels"

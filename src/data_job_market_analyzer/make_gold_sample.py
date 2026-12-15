"""Phase 2, step 4a: pick the posts of the gold set, to label by hand.

The gold set is a small sample of posts labelled by a person. We compare
the LLM (and the regex of Phase 1) with these labels to measure how often
each field is right. These numbers go in the README: they tell the reader
how far the extracted data can be trusted.

How the sample is drawn:

- from ALL candidate posts (also the ones the LLM marked as non-data), so
  we can also measure mistakes on ``is_data_role``;
- the same number of posts for every year (``POSTS_PER_YEAR``), so old
  posts (no "|" header, different style) are not drowned by recent ones
  and we can see if the quality changes over time;
- with a fixed seed, so the same sample is drawn every time.

The text written in the file is the text the LLM received (cut at the same
length), so the comparison is fair. The LLM answers are NOT in the file:
seeing them would influence the labelling.

Output: data/gold/gold_labels.csv, with empty columns to fill in by hand.
The file is never overwritten (it will contain hours of work), unless
``--force`` is given. How to fill it in: data/gold/LABELLING_GUIDE.md.

Run it with::

    uv run python -m data_job_market_analyzer.make_gold_sample
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from data_job_market_analyzer import config
from data_job_market_analyzer.extract_llm import truncate_text

logger = logging.getLogger(__name__)

# 4 posts x 15 years (2012-2026) = 60 posts, about one hour of labelling.
POSTS_PER_YEAR = 4

GOLD_SEED = 2026

# Columns to fill in by hand. Same names as the fields of schema.py, so the
# evaluation can compare them directly. We label only the fields the
# analysis relies on: is the post a data role, which skills, which salary.
LABEL_COLUMNS = [
    "is_data_role",
    "skills",
    "salary_min",
    "salary_max",
    "salary_currency",
    "salary_period",
    "notes",
]


def sample_per_year(
    posts: pd.DataFrame, posts_per_year: int, seed: int
) -> pd.DataFrame:
    """Draw ``posts_per_year`` random posts from every year.

    A year with fewer posts gives all of them.
    """
    years = posts["thread_month"].str[:4]

    samples = []
    for year in sorted(years.unique()):
        posts_of_year = posts[years == year]
        sample_size = min(posts_per_year, len(posts_of_year))
        samples.append(posts_of_year.sample(n=sample_size, random_state=seed))

    return pd.concat(samples).reset_index(drop=True)


def build_gold_template(sample: pd.DataFrame, max_chars: int) -> pd.DataFrame:
    """Keep id, month and text, then add the empty label columns."""
    template = pd.DataFrame(
        {
            "post_id": sample["post_id"],
            "thread_month": sample["thread_month"],
            "text": sample["clean_text"].apply(truncate_text, max_chars=max_chars),
        }
    )
    for column in LABEL_COLUMNS:
        template[column] = ""
    return template


def make_gold_sample(candidates_path: Path, out_path: Path, force: bool) -> None:
    """Write the gold set template, unless it already exists."""
    if out_path.exists() and not force:
        logger.error(
            "%s already exists: not overwritten (it may contain your labels). "
            "Use --force only if you really want to start again.",
            out_path,
        )
        return

    posts = pd.read_parquet(candidates_path)
    sample = sample_per_year(posts, POSTS_PER_YEAR, GOLD_SEED)
    template = build_gold_template(sample, config.LLM_MAX_TEXT_CHARS)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(out_path, index=False)
    logger.info("Wrote %d posts to label in %s", len(template), out_path)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Draw the gold set sample.")
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing gold file"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    make_gold_sample(
        candidates_path=config.PROCESSED_DIR / "candidates_parsed.parquet",
        out_path=config.GOLD_DIR / "gold_labels.csv",
        force=args.force,
    )


if __name__ == "__main__":
    main()

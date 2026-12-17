"""Step 2 of the pipeline: turn the raw HN threads into clean tables.

Input: the raw JSON files written by ``collect.py`` (data/raw/hn/YYYY-MM.json),
one file per month, each one a tree: thread -> job posts -> replies.

Output (in data/processed/):

- ``posts_clean.parquet``: every clean job post, one row per post.
- ``candidates.parquet``: only the posts that may be data roles
  (``is_data_candidate`` is True). This is the input of the next steps.
- ``pipeline_log.csv``: rows in and out of every step, for the data quality
  page of the app.

The steps, in order:

1. Load the top-level comments (the job posts) and ignore the replies.
2. Drop deleted posts.
3. Convert the HTML of each post to plain text.
4. Drop posts that are too short to be job posts.
5. Drop exact duplicates within the same month.
6. Flag the posts that mention data roles (keyword pre-filter).

Run it with::

    uv run python -m data_job_market_analyzer.clean
"""

import json
import logging
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from data_job_market_analyzer import config

logger = logging.getLogger(__name__)

# Posts shorter than this (in characters, after cleaning) are not job posts:
# they are usually meta comments such as "Can we let this thread die?".
MIN_TEXT_LENGTH = 100

# Job titles of data roles: a strong signal that the post is a data role.
# Each entry is a small regex; "s?" also accepts the plural.
ROLE_KEYWORDS = [
    r"data scien(?:ce|tists?)",
    r"data engineer(?:s|ing)?",
    r"data analysts?",
    r"analytics engineers?",
    r"machine learning engineers?",
    r"ML engineers?",
    r"MLOps",
    r"AI engineers?",
    r"applied scientists?",
    r"research scientists?",
    r"statisticians?",
    r"business intelligence",
    r"BI (?:analyst|engineer|developer)s?",
]

# Data/AI topics: a weak signal. A post can mention machine learning without
# hiring for a data role, so the LLM confirms these posts later.
TOPIC_KEYWORDS = [
    r"machine learning",
    r"deep learning",
    r"NLP",
    r"natural language processing",
    r"computer vision",
    r"LLMs?",
    r"large language models?",
    r"generative AI",
    r"GenAI",
]


def build_keyword_pattern(keywords: list[str]) -> re.Pattern:
    """Combine a list of keywords into one case-insensitive regex.

    ``\\b`` (word boundary) avoids matches inside other words, for example
    "NLP" inside "NLPX".
    """
    alternatives = "|".join(keywords)
    return re.compile(rf"\b(?:{alternatives})\b", flags=re.IGNORECASE)


ROLE_PATTERN = build_keyword_pattern(ROLE_KEYWORDS)
TOPIC_PATTERN = build_keyword_pattern(TOPIC_KEYWORDS)


# ---------------------------------------------------------------------------
# Pipeline log
# ---------------------------------------------------------------------------


def log_step(
    log_rows: list[dict], step: str, rows_in: int, rows_out: int, reason: str
) -> None:
    """Record how many rows a step kept and dropped, and log it."""
    rows_dropped = rows_in - rows_out
    log_rows.append(
        {
            "step": step,
            "rows_in": rows_in,
            "rows_out": rows_out,
            "rows_dropped": rows_dropped,
            "reason": reason,
        }
    )
    logger.info(
        "%-30s in=%6d  out=%6d  dropped=%6d", step, rows_in, rows_out, rows_dropped
    )


# ---------------------------------------------------------------------------
# Step 1: load the job posts
# ---------------------------------------------------------------------------


def list_raw_files(raw_dir: Path) -> list[Path]:
    """Return the monthly JSON files inside the dataset window, sorted."""
    selected_files = []

    for path in sorted(raw_dir.glob("*.json")):
        month = path.stem  # "2026-11.json" -> "2026-11"
        if config.FIRST_MONTH <= month <= config.LAST_MONTH:
            selected_files.append(path)

    return selected_files


def load_top_level_posts(raw_dir: Path) -> pd.DataFrame:
    """Read every monthly file and return one row per top-level comment.

    The top-level comments are the job posts. Their replies (the
    ``children`` of each comment) are questions and discussion, so we ignore
    them.
    """
    rows = []

    for path in list_raw_files(raw_dir):
        thread = json.loads(path.read_text(encoding="utf-8"))
        month = path.stem

        top_level_comments = thread.get("children") or []
        for comment in top_level_comments:
            rows.append(
                {
                    "post_id": comment["id"],
                    "thread_id": thread["id"],
                    "thread_month": month,
                    "posted_at": comment.get("created_at"),
                    "author": comment.get("author"),
                    "raw_html": comment.get("text"),
                }
            )

    posts = pd.DataFrame(rows)
    posts["posted_at"] = pd.to_datetime(posts["posted_at"], utc=True)
    return posts


# ---------------------------------------------------------------------------
# Step 2: drop deleted posts
# ---------------------------------------------------------------------------


def drop_deleted_posts(posts: pd.DataFrame) -> pd.DataFrame:
    """Drop posts that were deleted: the API returns no text or no author."""
    has_text = posts["raw_html"].notna()
    has_author = posts["author"].notna()
    return posts[has_text & has_author].copy()


# ---------------------------------------------------------------------------
# Step 3: HTML -> plain text
# ---------------------------------------------------------------------------


def html_to_text(raw_html: str) -> str:
    """Convert the HTML of one HN comment to plain text.

    - Each ``<p>`` starts a new line, so the first line of the post stays
      on its own line (since about 2016 it usually follows the convention
      "Company | Role | Location | ...").
    - Each link is replaced by its full URL (HN shortens long link texts).
    - HTML entities such as ``&#x27;`` or ``&amp;`` are decoded.
    - Repeated spaces are collapsed and empty lines removed.
    """
    soup = BeautifulSoup(raw_html, "html.parser")

    for link in soup.find_all("a"):
        url = link.get("href")
        if url is None:
            url = link.get_text()
        link.replace_with(url)

    for paragraph in soup.find_all("p"):
        paragraph.insert_before("\n")

    text = soup.get_text()

    clean_lines = []
    for line in text.split("\n"):
        line = " ".join(line.split())  # collapse spaces and tabs
        if line != "":
            clean_lines.append(line)

    return "\n".join(clean_lines)


def add_clean_text(posts: pd.DataFrame) -> pd.DataFrame:
    """Add the ``clean_text`` column, computed from ``raw_html``."""
    posts = posts.copy()
    posts["clean_text"] = posts["raw_html"].apply(html_to_text)
    return posts


# ---------------------------------------------------------------------------
# Step 4: drop posts that are too short
# ---------------------------------------------------------------------------


def drop_non_job_posts(posts: pd.DataFrame) -> pd.DataFrame:
    """Drop posts shorter than MIN_TEXT_LENGTH characters."""
    text_length = posts["clean_text"].str.len()
    return posts[text_length >= MIN_TEXT_LENGTH].copy()


# ---------------------------------------------------------------------------
# Step 5: drop duplicates within a month
# ---------------------------------------------------------------------------


def drop_duplicates_within_month(posts: pd.DataFrame) -> pd.DataFrame:
    """Drop posts with the same text in the same month, keeping the first one.

    Duplicates across different months are kept: a company that posts the
    same offer every month is really hiring every month.
    """
    posts = posts.sort_values("posted_at")
    posts = posts.drop_duplicates(subset=["thread_month", "clean_text"], keep="first")
    return posts.copy()


# ---------------------------------------------------------------------------
# Step 6: keyword pre-filter for data roles
# ---------------------------------------------------------------------------


def find_keywords(pattern: re.Pattern, text: str) -> str:
    """Return the keywords found in ``text``, lowercase, sorted, "; "-separated.

    Returns an empty string when nothing is found.
    """
    matches = pattern.findall(text)
    unique_matches = sorted({match.lower() for match in matches})
    return "; ".join(unique_matches)


def get_first_line(text: str) -> str:
    """Return the first line of a text.

    It is NOT always the job title: before 2016 it is often only a company
    or a city. ``parse_header.py`` looks for the role inside it later.
    """
    return text.split("\n")[0]


def flag_data_candidates(posts: pd.DataFrame) -> pd.DataFrame:
    """Add the columns that explain the keyword pre-filter.

    - ``first_line``: first line of the post, unchanged.
    - ``role_keywords`` / ``topic_keywords``: keywords found in the text.
    - ``has_role_keyword`` / ``has_topic_keyword``: strong and weak signal.
    - ``match_in_first_line``: a role keyword appears in the first line.
    - ``is_data_candidate``: at least one role or topic keyword.
    """
    posts = posts.copy()

    posts["first_line"] = posts["clean_text"].apply(get_first_line)

    posts["role_keywords"] = posts["clean_text"].apply(
        lambda text: find_keywords(ROLE_PATTERN, text)
    )
    posts["topic_keywords"] = posts["clean_text"].apply(
        lambda text: find_keywords(TOPIC_PATTERN, text)
    )

    posts["has_role_keyword"] = posts["role_keywords"] != ""
    posts["has_topic_keyword"] = posts["topic_keywords"] != ""
    posts["match_in_first_line"] = posts["first_line"].str.contains(ROLE_PATTERN)

    posts["is_data_candidate"] = posts["has_role_keyword"] | posts["has_topic_keyword"]
    return posts


# ---------------------------------------------------------------------------
# Whole step
# ---------------------------------------------------------------------------


def clean(raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Run steps 1-6 and write the two tables and the pipeline log."""
    log_rows: list[dict] = []

    posts = load_top_level_posts(raw_dir)
    log_step(log_rows, "load_top_level_posts", len(posts), len(posts), "")

    rows_before = len(posts)
    posts = drop_deleted_posts(posts)
    log_step(log_rows, "drop_deleted_posts", rows_before, len(posts), "deleted")

    posts = add_clean_text(posts)

    rows_before = len(posts)
    posts = drop_non_job_posts(posts)
    log_step(
        log_rows,
        "drop_non_job_posts",
        rows_before,
        len(posts),
        f"text shorter than {MIN_TEXT_LENGTH} characters",
    )

    rows_before = len(posts)
    posts = drop_duplicates_within_month(posts)
    log_step(
        log_rows,
        "drop_duplicates_within_month",
        rows_before,
        len(posts),
        "same text in the same month",
    )

    posts = flag_data_candidates(posts)
    candidates = posts[posts["is_data_candidate"]]
    log_step(
        log_rows,
        "flag_data_candidates",
        len(posts),
        len(candidates),
        "no data role or topic keyword",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    posts.to_parquet(out_dir / "posts_clean.parquet", index=False)
    candidates.to_parquet(out_dir / "candidates.parquet", index=False)
    pd.DataFrame(log_rows).to_csv(out_dir / "pipeline_log.csv", index=False)

    logger.info(
        "Wrote %d posts and %d candidates to %s", len(posts), len(candidates), out_dir
    )
    return posts


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    clean(raw_dir=config.RAW_HN_DIR, out_dir=config.PROCESSED_DIR)


if __name__ == "__main__":
    main()

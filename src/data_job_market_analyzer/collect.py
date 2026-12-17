"""Step 1 of the pipeline: download the "Ask HN: Who is hiring?" threads.

Logic:

1. One search call lists every story posted by the ``whoishiring`` account
   (it posts three threads a month: "Who is hiring?", "Who wants to be
   hired?" and "Freelancer? Seeking freelancer?"). We keep only the
   "Who is hiring?" ones.
2. One call per thread to the ``items`` endpoint returns the whole thread,
   with all its comments nested as a tree.
3. Each thread is saved as-is (raw JSON) in ``data/raw/hn/YYYY-MM.json``.
   Cleaning happens later, in ``clean.py``, so we can always re-run the
   cleaning without downloading again.

Run it with::

    uv run python -m data_job_market_analyzer.collect
"""

import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from data_job_market_analyzer import config
from data_job_market_analyzer.http_client import get_json

logger = logging.getLogger(__name__)

HIRING_TITLE_PREFIX = "Ask HN: Who is hiring?"

# HN accounts that post the monthly threads. "whoishiring" is the usual bot;
# in April and May 2015 the threads were posted by "_whoishiring" instead.
BOT_ACCOUNTS = ["whoishiring", "_whoishiring"]

# Titles look like "Ask HN: Who is hiring? (December 2026)".
# The regex captures the month name and the year inside the parentheses.
TITLE_MONTH_PATTERN = re.compile(r"\((?P<month>[A-Za-z]+)\s+(?P<year>\d{4})\)")

# Month name -> month number. Written by hand so it never depends on the
# language of the operating system.
MONTH_NUMBERS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


@dataclass(frozen=True)
class Thread:
    """One monthly "Who is hiring?" thread, as listed by the search API."""

    story_id: int
    title: str
    month: str  # "YYYY-MM"
    num_comments: int


def month_from_title(title: str, created_at_i: int) -> str:
    """Return the thread month as "YYYY-MM".

    The month written in the title is the reliable one. If the title has no
    month, fall back to the creation date (threads are posted on the 1st).
    """
    match = TITLE_MONTH_PATTERN.search(title)

    if match is not None:
        month_name = match.group("month").lower()
        year = match.group("year")
        month_number = MONTH_NUMBERS.get(month_name)

        if month_number is not None:
            return f"{year}-{month_number:02d}"

    # Fallback: use the Unix timestamp of the post.
    created_at = datetime.fromtimestamp(created_at_i, tz=UTC)
    return created_at.strftime("%Y-%m")


def is_hiring_thread(title: str) -> bool:
    """True if the story is a "Who is hiring?" thread.

    The comparison ignores upper/lower case, because the 2011-2012 threads
    are titled "Who is Hiring?" with a capital H.
    """
    return title.lower().startswith(HIRING_TITLE_PREFIX.lower())


def thread_from_search_hit(hit: dict) -> Thread:
    """Build a Thread from one result of the search API."""
    title = hit["title"]

    num_comments = hit.get("num_comments")
    if num_comments is None:
        num_comments = 0

    return Thread(
        story_id=int(hit["objectID"]),
        title=title,
        month=month_from_title(title, hit["created_at_i"]),
        num_comments=num_comments,
    )


def keep_one_thread_per_month(threads: list[Thread]) -> list[Thread]:
    """Keep one thread per month, sorted from oldest to newest.

    If a month appears twice (rare: a re-post), we keep the thread with more
    comments, because it is the one people actually used.
    """
    best_thread_by_month: dict[str, Thread] = {}

    for thread in threads:
        if thread.month not in best_thread_by_month:
            best_thread_by_month[thread.month] = thread
            continue

        current_best = best_thread_by_month[thread.month]
        logger.warning(
            "Two threads for %s (stories %d and %d): keeping the bigger one",
            thread.month,
            current_best.story_id,
            thread.story_id,
        )
        if thread.num_comments > current_best.num_comments:
            best_thread_by_month[thread.month] = thread

    sorted_months = sorted(best_thread_by_month.keys())
    return [best_thread_by_month[month] for month in sorted_months]


def search_bot_stories(account: str) -> list[dict]:
    """Return all stories posted by one bot account (one search call).

    ``search_by_date`` with ``tags=story,author_<account>`` returns only the
    stories of that account. The main bot posts about 3 stories a month
    since 2011, so fewer than 600 in total: one page of 1000 hits is enough.
    """
    url = f"{config.HN_API_BASE_URL}/search_by_date"
    params = {"tags": f"story,author_{account}", "hitsPerPage": 1000}
    data = get_json(url, params=params)

    hits = data["hits"]
    logger.info("Search returned %d stories by %s", len(hits), account)

    number_of_pages = data.get("nbPages", 1)
    if number_of_pages > 1:
        logger.warning("More than one page of results: some threads are missing")

    return hits


def list_threads() -> list[Thread]:
    """List all "Who is hiring?" threads, oldest first."""
    hiring_threads = []

    for account in BOT_ACCOUNTS:
        hits = search_bot_stories(account)

        for hit in hits:
            title = hit.get("title") or ""
            if is_hiring_thread(title):
                hiring_threads.append(thread_from_search_hit(hit))

    threads = keep_one_thread_per_month(hiring_threads)
    logger.info("Kept %d 'Who is hiring?' threads", len(threads))
    return threads


def thread_file_path(thread: Thread, out_dir: Path) -> Path:
    """Path of the raw JSON file of a thread, e.g. data/raw/hn/2026-12.json."""
    return out_dir / f"{thread.month}.json"


def download_thread(thread: Thread, out_dir: Path) -> Path:
    """Download one thread with all its comments and save it as raw JSON."""
    url = f"{config.HN_API_BASE_URL}/items/{thread.story_id}"
    item = get_json(url)

    # Write to a temporary file first, then rename it. If the script stops
    # in the middle of writing, we never leave a broken JSON file behind.
    out_path = thread_file_path(thread, out_dir)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)

    top_level_comments = item.get("children") or []
    logger.info(
        "Saved %s: %d top-level comments (story %d)",
        out_path.name,
        len(top_level_comments),
        thread.story_id,
    )
    return out_path


def collect(since: str | None = None, force: bool = False) -> list[Path]:
    """Download the threads between FIRST_MONTH and LAST_MONTH (see config).

    ``since`` ("YYYY-MM") can restrict the download to recent months, which
    is handy for a quick test.

    Files that already exist are skipped (unless ``force`` is True), so the
    script can be stopped and restarted without downloading twice.
    """
    out_dir = config.RAW_HN_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    threads = list_threads()

    # Keep only the months of the dataset window defined in config.py.
    threads = [
        thread
        for thread in threads
        if config.FIRST_MONTH <= thread.month <= config.LAST_MONTH
    ]

    if since is not None:
        threads = [thread for thread in threads if thread.month >= since]
    logger.info("%d threads to check in %s", len(threads), out_dir)

    saved_paths = []
    for thread in threads:
        out_path = thread_file_path(thread, out_dir)

        if out_path.exists() and not force:
            logger.debug("Skip %s (already downloaded)", out_path.name)
            saved_paths.append(out_path)
            continue

        saved_paths.append(download_thread(thread, out_dir))

        # Short pause between two downloads, to be polite with the API.
        time.sleep(config.HN_REQUEST_PAUSE_S)

    return saved_paths


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description='Download the "Ask HN: Who is hiring?" threads.'
    )
    parser.add_argument("--since", help="first month to download, e.g. 2019-01")
    parser.add_argument("--force", action="store_true", help="re-download files")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logs")
    args = parser.parse_args()

    # -v shows every API call; by default we only show the main steps.
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    paths = collect(since=args.since, force=args.force)
    logger.info("Done: %d thread files in %s", len(paths), config.RAW_HN_DIR)


if __name__ == "__main__":
    main()

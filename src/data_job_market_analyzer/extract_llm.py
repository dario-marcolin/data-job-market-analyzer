"""Phase 2, step 2: extract structured fields from the posts with an LLM.

For every candidate post, the LLM reads the text and fills the schema of
``schema.py`` (data role or not, role titles, skills, seniority, remote,
country, salary). Every answer is saved in a cache file, one JSON line per
post::

    {"post_id": 123, "model": "...", "prompt_version": "v1",
     "extracted_at": "2026-12-15T10:00:00+00:00", "extraction": {...}}

Main ideas:

- **Batches**: we send several posts in one request (``LLM_BATCH_SIZE``),
  because the free tier limits the number of requests per day.
- **Cache and resume**: each batch is appended to the cache as soon as it
  comes back. At start-up we read the cache and skip the posts already
  done, so the script can be stopped and run again at any time (for
  example every day, when the daily quota is reset) without losing work.
- **Order**: posts with a role keyword (strong signal) come first, then
  the others; inside each group the order is random but fixed (seed). A
  partial cache is therefore a fair sample of all the years.
- **Parallel requests**: ``LLM_WORKERS`` batches are sent at the same
  time (one "round"), because each request waits several seconds for the
  LLM. The cache is written only by the main thread, after each round.
- **Errors**: a batch whose answer is not valid is logged and skipped; it
  is not saved, so the next run tries it again. When the quota is used up
  the script stops cleanly.

Input: data/processed/candidates_parsed.parquet (written by
``parse_header.py``). Output: data/raw/llm_cache.jsonl.

Run it with::

    uv run python -m data_job_market_analyzer.extract_llm --max-batches 1
"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import openai
import pandas as pd

from data_job_market_analyzer import config
from data_job_market_analyzer.schema import BatchExtraction, PostExtraction

logger = logging.getLogger(__name__)

# Regex fields from Phase 1 that we pass to the LLM as hints. The key is the
# column, the value is the label the LLM sees.
HINT_COLUMNS = {
    "hdr_company": "company",
    "hdr_role": "role",
    "hdr_location": "location",
    "hdr_remote_type": "remote",
    "hdr_salary_text": "salary",
}

SYSTEM_PROMPT = """\
You extract structured data from job posts published in the monthly \
"Ask HN: Who is hiring?" threads on Hacker News.

You receive several posts. Each post starts with its post_id, may have \
hints read by a regex from its first line, and then its full text. The \
hints can be wrong or incomplete: always trust the text first.

For EVERY post, return one object with the same post_id. Rules:
- Only use information written in the post. Never guess. If a field is \
not stated, leave it empty (null or an empty list).
- Only the roles the post is HIRING for count. People already in the team \
("you will work with our data scientists") are not open roles.
- is_data_role is true only if at least one open role is a data or AI \
role. Then role_titles lists those roles, copied as written, and is never \
empty. A generic role (for example "Software Engineer") is not a data role, \
even in a company that works with data.
- skills: technical skills needed for the data and AI roles, copied \
as written, without renaming, correcting or merging them. One item per \
skill, as a short name (for example "machine learning", not a sentence). \
Leave out skills that belong only to other roles of the same post (for \
example the frontend stack of a frontend role). If the post gives one \
shared stack for all its roles, include it. Empty list if is_data_role is \
false.
- seniority: each level at most once.
- country_codes: one code for each country where the job can be done on \
site, including every office listed as an option.
- Salaries: plain numbers (120k -> 120000). Do not convert currencies.
"""


# ---------------------------------------------------------------------------
# Input: which posts, in which order
# ---------------------------------------------------------------------------


def load_candidates(path: Path) -> pd.DataFrame:
    """Read the candidate posts written by Phase 1."""
    posts = pd.read_parquet(path)
    logger.info("Loaded %d candidate posts from %s", len(posts), path)
    return posts


def order_posts(posts: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Strong-signal posts first, then the others; random order inside each.

    ``sample(frac=1)`` shuffles all the rows; a stable sort on the signal
    then puts the strong ones first while keeping the shuffled order inside
    each group.
    """
    shuffled = posts.sample(frac=1, random_state=seed)
    ordered = shuffled.sort_values("has_role_keyword", ascending=False, kind="stable")
    return ordered.reset_index(drop=True)


def load_done_post_ids(cache_path: Path) -> set[int]:
    """Return the post_ids already saved in the cache.

    If the script was killed while writing, the last line can be cut in
    half: we skip lines that are not valid JSON instead of crashing.
    """
    done_ids: set[int] = set()
    if not cache_path.exists():
        return done_ids

    with cache_path.open(encoding="utf-8") as cache_file:
        for line_number, line in enumerate(cache_file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Cache line %d is not valid JSON, skipped", line_number)
                continue
            done_ids.add(int(record["post_id"]))

    return done_ids


def split_into_batches(posts: pd.DataFrame, batch_size: int) -> list[pd.DataFrame]:
    """Cut the table into consecutive pieces of ``batch_size`` rows."""
    batches = []
    for start in range(0, len(posts), batch_size):
        batches.append(posts.iloc[start : start + batch_size])
    return batches


# ---------------------------------------------------------------------------
# Building the request
# ---------------------------------------------------------------------------


def truncate_text(text: str, max_chars: int) -> str:
    """Cut a long text, and say so, so the LLM knows the text is not whole."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " [...text cut...]"


def format_hints(post: pd.Series) -> str:
    """Return the non-empty regex fields as 'label: value' lines."""
    hint_lines = []
    for column, label in HINT_COLUMNS.items():
        value = post.get(column)
        if isinstance(value, str) and value.strip():
            hint_lines.append(f"{label}: {value.strip()}")
    return "\n".join(hint_lines)


def format_post(post: pd.Series, max_chars: int) -> str:
    """Return one post as the block of text the LLM reads."""
    parts = [f"### post_id: {post['post_id']}"]

    hints = format_hints(post)
    if hints:
        parts.append("Regex hints:\n" + hints)

    parts.append("Text:\n" + truncate_text(post["clean_text"], max_chars))
    return "\n".join(parts)


def build_messages(batch: pd.DataFrame, max_chars: int) -> list[dict]:
    """Return the chat messages for one batch: instructions + the posts."""
    post_blocks = []
    for _, post in batch.iterrows():
        post_blocks.append(format_post(post, max_chars))

    user_content = "\n\n".join(post_blocks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# Calling the LLM
# ---------------------------------------------------------------------------


def make_client() -> openai.OpenAI:
    """Create the OpenAI-compatible client, with the key read from .env.

    The .env file is already loaded by ``config`` when it is imported.
    """
    api_key = os.environ.get(config.LLM_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"{config.LLM_API_KEY_ENV} is not set: add it to the .env file."
        )

    # max_retries: the client itself waits and retries on short errors
    # (429 "too many requests per minute", 5xx), with exponential backoff.
    return openai.OpenAI(
        base_url=config.LLM_BASE_URL,
        api_key=api_key,
        max_retries=5,
    )


def extract_batch(client: openai.OpenAI, batch: pd.DataFrame) -> BatchExtraction:
    """Send one batch to the LLM and return its answer, already validated.

    ``parse()`` sends the JSON schema of ``BatchExtraction`` (structured
    output) and checks the answer with Pydantic.
    """
    messages = build_messages(batch, config.LLM_MAX_TEXT_CHARS)

    # Settings sent with every request. reasoning_effort is added only when
    # it is set, because models without reasoning may refuse it.
    request_options = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "response_format": BatchExtraction,
        "temperature": config.LLM_TEMPERATURE,
    }
    if config.LLM_REASONING_EFFORT:
        request_options["reasoning_effort"] = config.LLM_REASONING_EFFORT

    response = client.chat.completions.parse(**request_options)

    # Tokens used by this request: needed to estimate the cost of a full run.
    # Reasoning tokens (if any) are already counted in completion_tokens.
    if response.usage is not None:
        logger.info(
            "Tokens: %d in, %d out",
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        )

    answer = response.choices[0].message.parsed
    if answer is None:
        raise ValueError("The LLM answer could not be read as BatchExtraction")
    return answer


def keep_requested_posts(
    answer: BatchExtraction, requested_ids: set[int]
) -> list[PostExtraction]:
    """Keep only answers for posts we sent, once each.

    The LLM can forget a post, repeat one or invent a post_id. Forgotten
    posts are not saved, so the next run sends them again.
    """
    kept: list[PostExtraction] = []
    seen_ids: set[int] = set()

    for extraction in answer.posts:
        if extraction.post_id not in requested_ids:
            logger.warning("Unknown post_id %d in the answer", extraction.post_id)
            continue
        if extraction.post_id in seen_ids:
            continue
        seen_ids.add(extraction.post_id)
        kept.append(extraction)

    missing_ids = requested_ids - seen_ids
    if missing_ids:
        logger.warning("No answer for posts %s", sorted(missing_ids))

    return kept


# ---------------------------------------------------------------------------
# Writing the cache
# ---------------------------------------------------------------------------


def make_cache_record(extraction: PostExtraction) -> dict:
    """Wrap one extraction with the information needed to reproduce it."""
    return {
        "post_id": extraction.post_id,
        "model": config.LLM_MODEL,
        "prompt_version": config.LLM_PROMPT_VERSION,
        "extracted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "extraction": extraction.model_dump(mode="json"),
    }


def file_ends_with_newline(path: Path) -> bool:
    """True if the file is empty or missing, or its last byte is a newline."""
    if not path.exists() or path.stat().st_size == 0:
        return True
    with path.open("rb") as file:
        file.seek(-1, os.SEEK_END)
        return file.read(1) == b"\n"


def append_to_cache(cache_path: Path, extractions: list[PostExtraction]) -> None:
    """Add one JSON line per post at the end of the cache file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # If a previous run was killed in the middle of a line, start on a new
    # line, so the cut line does not swallow the first new record.
    needs_newline = not file_ends_with_newline(cache_path)

    with cache_path.open("a", encoding="utf-8") as cache_file:
        if needs_newline:
            cache_file.write("\n")
        for extraction in extractions:
            record = make_cache_record(extraction)
            cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def split_into_rounds(
    batches: list[pd.DataFrame], round_size: int
) -> list[list[pd.DataFrame]]:
    """Group the batches in rounds of ``round_size`` (one batch per worker)."""
    rounds = []
    for start in range(0, len(batches), round_size):
        rounds.append(batches[start : start + round_size])
    return rounds


def run_round(
    client: openai.OpenAI, round_batches: list[pd.DataFrame]
) -> tuple[list[PostExtraction], bool]:
    """Send the batches of one round in parallel and collect the answers.

    Each batch goes to its own thread, so the requests wait for the LLM at
    the same time instead of one after the other. Only this function (the
    main thread) touches the results: the threads just call the API.

    Returns the extractions of the round and True if the rate limit was
    reached (then the run must stop).
    """
    extractions: list[PostExtraction] = []
    rate_limit_reached = False

    with ThreadPoolExecutor(max_workers=len(round_batches)) as executor:
        # Remember which batch each running request belongs to.
        future_to_batch = {}
        for batch in round_batches:
            future = executor.submit(extract_batch, client, batch)
            future_to_batch[future] = batch

        for future in as_completed(future_to_batch):
            batch = future_to_batch[future]
            requested_ids = set(batch["post_id"].astype(int))

            try:
                answer = future.result()
            except openai.RateLimitError:
                # The client already retried several times: the quota is
                # most likely used up. Finish the round, then stop.
                logger.error("Rate limit still reached after retries.")
                rate_limit_reached = True
                continue
            except Exception as error:
                # Invalid JSON, schema error, server error... Skip this batch:
                # it is not in the cache, so the next run will try it again.
                logger.error(
                    "Batch with posts %s failed (%s): skipped",
                    sorted(requested_ids),
                    error,
                )
                continue

            extractions.extend(keep_requested_posts(answer, requested_ids))

    return extractions, rate_limit_reached


def extract(
    candidates_path: Path, cache_path: Path, max_batches: int | None = None
) -> int:
    """Extract every post not yet in the cache. Return the posts saved."""
    posts = order_posts(load_candidates(candidates_path), config.LLM_SHUFFLE_SEED)

    done_ids = load_done_post_ids(cache_path)
    todo = posts[~posts["post_id"].isin(done_ids)]
    logger.info("%d posts already in the cache, %d to do", len(done_ids), len(todo))

    batches = split_into_batches(todo, config.LLM_BATCH_SIZE)
    if max_batches is not None:
        batches = batches[:max_batches]

    # One round = LLM_WORKERS batches sent at the same time.
    rounds = split_into_rounds(batches, config.LLM_WORKERS)
    logger.info(
        "%d batches in %d rounds of up to %d parallel requests",
        len(batches),
        len(rounds),
        config.LLM_WORKERS,
    )

    client = make_client()
    saved_count = 0

    for round_number, round_batches in enumerate(rounds, start=1):
        extractions, rate_limit_reached = run_round(client, round_batches)

        # Save after every round, so a crash loses at most one round.
        append_to_cache(cache_path, extractions)
        saved_count += len(extractions)
        logger.info(
            "Round %d/%d: %d posts saved (%d in this run)",
            round_number,
            len(rounds),
            len(extractions),
            saved_count,
        )

        if rate_limit_reached:
            logger.error("Stopping: run the script again later to continue.")
            break

        # Pause between two rounds, to stay below the per-minute limit.
        time.sleep(config.LLM_REQUEST_PAUSE_S)

    return saved_count


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Extract structured fields from the candidate posts."
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="stop after this many batches (useful for tests)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logs")
    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    saved_count = extract(
        candidates_path=config.PROCESSED_DIR / "candidates_parsed.parquet",
        cache_path=config.LLM_CACHE_PATH,
        max_batches=args.max_batches,
    )
    logger.info("Done: %d posts saved in %s", saved_count, config.LLM_CACHE_PATH)


if __name__ == "__main__":
    main()

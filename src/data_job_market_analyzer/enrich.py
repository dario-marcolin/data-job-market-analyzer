"""Phase 2, step 5: build the final tables from the validated extractions.

This is the step that turns the LLM answers into the tables the analysis
and the app use. It works in "tidy" form:

- ``posts.parquet``: ONE ROW PER DATA-ROLE POST (the candidates the LLM
  did not confirm are left out: they stay in extractions_validated.parquet,
  which keeps the full record). Every field has one value, already chosen:
  when the LLM found nothing but the regex of Phase 1 did, the regex value
  is used, and a ``*_source`` column says where the value comes from.
- ``post_skills.parquet``: ONE ROW PER POST AND SKILL. A post has many
  skills, and counting or comparing skills needs one row per skill. In
  Phase 4 this table gets a ``skill_canonical`` column.

Choices (see the Phase 2 dev log):

- Countries: a small dictionary gives a readable name to the countries
  with at least about 1% of the data posts; all the others become "Other".
- Salaries: no currency conversion. Only yearly salaries in USD (about 80%
  of the salaries, almost all US posts) get the ``usd_salary_*`` columns
  used by the analysis; the original values stay in the other columns.

Input: data/processed/candidates_parsed.parquet (Phase 1) and
data/processed/extractions_validated.parquet (``validate.py``).
Output: data/processed/posts.parquet and data/processed/post_skills.parquet.

Run it with::

    uv run python -m data_job_market_analyzer.enrich
"""

import logging
from pathlib import Path

import pandas as pd

from data_job_market_analyzer import config

logger = logging.getLogger(__name__)

# Countries with at least about 1% of the data posts. The other 75 countries
# together are a long tail and are grouped as "Other".
COUNTRY_NAMES = {
    "US": "United States",
    "GB": "United Kingdom",
    "CA": "Canada",
    "DE": "Germany",
    "NL": "Netherlands",
    "FR": "France",
    "IN": "India",
    "CN": "China",
    "ES": "Spain",
    "CH": "Switzerland",
    "AU": "Australia",
}
OTHER_COUNTRY = "Other"

# Columns taken from the Phase 1 table.
CANDIDATE_COLUMNS = [
    "post_id",
    "thread_month",
    "posted_at",
    "hdr_company",
    "hdr_remote_type",
]

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def empty_to_none(value: object) -> object:
    """Turn an empty or blank string into None; leave other values as they are."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def as_list(value: object) -> list:
    """Return a plain Python list (parquet gives numpy arrays, or None)."""
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    return list(value)


# ---------------------------------------------------------------------------
# Step 1: join the LLM answers with the Phase 1 table
# ---------------------------------------------------------------------------


def join_extractions(
    candidates: pd.DataFrame, extractions: pd.DataFrame
) -> pd.DataFrame:
    """Left join on post_id: every candidate is kept, with or without answer.

    A candidate without an LLM answer (missing from the cache) gets empty
    LLM fields and ``has_llm_answer = False``.
    """
    posts = candidates[CANDIDATE_COLUMNS].merge(
        extractions, on="post_id", how="left", validate="one_to_one"
    )
    posts["has_llm_answer"] = posts["prompt_version"].notna()

    # Without an answer we cannot say it is a data role: count it as not.
    posts["is_data_role"] = posts["is_data_role"].fillna(False).astype(bool)

    missing_count = (~posts["has_llm_answer"]).sum()
    if missing_count:
        logger.warning("%d candidates have no LLM answer", missing_count)
    return posts


# ---------------------------------------------------------------------------
# Step 2: one value per field, with its source
# ---------------------------------------------------------------------------


def choose_remote_type(llm_value: object, regex_value: object) -> tuple:
    """Return (value, source): the LLM first, the regex as a fallback."""
    llm_value = empty_to_none(llm_value)
    regex_value = empty_to_none(regex_value)

    if llm_value is not None and not pd.isna(llm_value):
        return llm_value, "llm"
    if regex_value is not None:
        return regex_value, "regex"
    return None, None


def add_remote_type(posts: pd.DataFrame) -> pd.DataFrame:
    """Fill ``remote_type`` and ``remote_type_source``."""
    chosen = [
        choose_remote_type(llm_value, regex_value)
        for llm_value, regex_value in zip(
            posts["remote_type"], posts["hdr_remote_type"], strict=True
        )
    ]
    posts["remote_type"] = [value for value, _ in chosen]
    posts["remote_type_source"] = [source for _, source in chosen]
    return posts


def add_company(posts: pd.DataFrame) -> pd.DataFrame:
    """The company comes only from the regex (the LLM does not extract it)."""
    company = posts["hdr_company"].str.strip()
    has_company = company.notna() & (company != "")

    # where() keeps the value where the condition is True, else missing.
    posts["company"] = company.where(has_company)
    posts["company_source"] = pd.Series("regex", index=posts.index).where(has_company)
    return posts


# ---------------------------------------------------------------------------
# Step 3: readable country names
# ---------------------------------------------------------------------------


def country_names(country_codes: list[str]) -> list[str]:
    """Map codes to names; codes outside the dictionary become "Other" once.

    ["US", "BR", "AR"] -> ["United States", "Other"]
    """
    names = []
    for code in country_codes:
        name = COUNTRY_NAMES.get(code, OTHER_COUNTRY)
        if name not in names:
            names.append(name)
    return names


def add_country_names(posts: pd.DataFrame) -> pd.DataFrame:
    """Add ``country_names``, one readable name per country of the post."""
    posts["country_codes"] = posts["country_codes"].apply(as_list)
    posts["country_names"] = posts["country_codes"].apply(country_names)
    return posts


# ---------------------------------------------------------------------------
# Step 4: salaries used by the analysis
# ---------------------------------------------------------------------------


def add_usd_salary(posts: pd.DataFrame) -> pd.DataFrame:
    """Copy the salary to ``usd_salary_min/max`` only if yearly and in USD."""
    is_usd_yearly = (posts["salary_currency"] == "USD") & (
        posts["salary_period"] == "year"
    )
    posts["usd_salary_min"] = posts["salary_min"].where(is_usd_yearly)
    posts["usd_salary_max"] = posts["salary_max"].where(is_usd_yearly)
    return posts


# ---------------------------------------------------------------------------
# Step 5: the two output tables
# ---------------------------------------------------------------------------

POSTS_COLUMNS = [
    "post_id",
    "thread_month",
    "posted_at",
    "year",
    "company",
    "company_source",
    "role_titles",
    "seniority",
    "remote_type",
    "remote_type_source",
    "country_codes",
    "country_names",
    "salary_min",
    "salary_max",
    "salary_currency",
    "salary_period",
    "usd_salary_min",
    "usd_salary_max",
    "skill_count",
    "validation_flags",
    "model",
    "prompt_version",
]


def build_posts_table(posts: pd.DataFrame) -> pd.DataFrame:
    """Keep the data roles only, then list columns, year, skill count, order.

    List fields stay lists: an empty list means "the post does not state
    any" (no country, no seniority...). Single fields use a missing value.
    """
    data_posts = posts[posts["is_data_role"]].copy()
    logger.info(
        "Kept %d data-role posts, left out %d non-data candidates",
        len(data_posts),
        len(posts) - len(data_posts),
    )

    for column in ["role_titles", "seniority", "skills", "validation_flags"]:
        data_posts[column] = data_posts[column].apply(as_list)

    data_posts["year"] = data_posts["thread_month"].str[:4].astype(int)
    data_posts["skill_count"] = data_posts["skills"].apply(len)
    return data_posts[POSTS_COLUMNS].reset_index(drop=True)


def build_post_skills_table(posts: pd.DataFrame) -> pd.DataFrame:
    """One row per (post, skill), for data-role posts only.

    ``explode`` turns a row with a list of 3 skills into 3 rows; posts with
    an empty list give a row with a missing skill, which we drop.
    """
    data_posts = posts[posts["is_data_role"]]
    post_skills = (
        data_posts[["post_id", "skills"]]
        .explode("skills")
        .rename(columns={"skills": "skill_raw"})
        .dropna(subset=["skill_raw"])
        .reset_index(drop=True)
    )
    return post_skills


def enrich(
    candidates_path: Path,
    extractions_path: Path,
    posts_path: Path,
    post_skills_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and write ``posts`` and ``post_skills``."""
    candidates = pd.read_parquet(candidates_path)
    extractions = pd.read_parquet(extractions_path)

    posts = join_extractions(candidates, extractions)
    posts = add_remote_type(posts)
    posts = add_company(posts)
    posts = add_country_names(posts)
    posts = add_usd_salary(posts)

    # post_skills is built before build_posts_table, which drops "skills".
    posts["skills"] = posts["skills"].apply(as_list)
    post_skills = build_post_skills_table(posts)
    posts_table = build_posts_table(posts)

    posts_path.parent.mkdir(parents=True, exist_ok=True)
    posts_table.to_parquet(posts_path, index=False)
    post_skills.to_parquet(post_skills_path, index=False)

    logger.info("posts: %d data-role posts -> %s", len(posts_table), posts_path)
    logger.info(
        "post_skills: %d rows, %d distinct raw skills -> %s",
        len(post_skills),
        post_skills["skill_raw"].nunique(),
        post_skills_path,
    )
    return posts_table, post_skills


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    enrich(
        candidates_path=config.PROCESSED_DIR / "candidates_parsed.parquet",
        extractions_path=config.PROCESSED_DIR / "extractions_validated.parquet",
        posts_path=config.PROCESSED_DIR / "posts.parquet",
        post_skills_path=config.PROCESSED_DIR / "post_skills.parquet",
    )


if __name__ == "__main__":
    main()

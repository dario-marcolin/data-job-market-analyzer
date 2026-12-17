"""Phase 2, step 4b: measure the extraction against the gold set.

The gold set (``data/gold/gold_labels.csv``) contains 60 posts labelled by
hand. Here we compare those labels with:

- the final LLM answers (after the validation rules), and
- a simple baseline from Phase 1: the role keyword (strong signal) for
  "is it a data role?" and the regex salary field for "is there a salary?".

Three questions, one small function each:

1. ``is_data_role``: accuracy, precision and recall.
2. skills: how many of the true skills the LLM found (recall) and how many
   of the skills it gave are right (precision). Spellings are compared after
   a light normalisation ("Python 3" and "python3" are the same).
3. salary: is a salary found when there is one, and are min, max, currency
   and period right?

Output: the report is printed and saved in data/gold/gold_report.csv (it is
small and goes in the README).

Run it with::

    uv run python -m data_job_market_analyzer.evaluate_gold
"""

import logging
import re
from pathlib import Path

import pandas as pd

from data_job_market_analyzer import config

logger = logging.getLogger(__name__)

# Separator of the list cells in the gold file ("Python; SQL; Spark").
LIST_SEPARATOR = ";"

# Two salary amounts are "the same" if they differ by less than 1%.
SALARY_TOLERANCE = 0.01

# ---------------------------------------------------------------------------
# Reading the gold file
# ---------------------------------------------------------------------------


def parse_bool(value: str) -> bool | None:
    """'TRUE' / 'true' / '1' -> True, 'FALSE' / '0' -> False, empty -> None."""
    value = str(value).strip().lower()
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    return None


def parse_list(value: str) -> list[str]:
    """'Python; SQL' -> ['Python', 'SQL']; empty cell -> []."""
    items = []
    for item in str(value).split(LIST_SEPARATOR):
        item = item.strip()
        if item:
            items.append(item)
    return items


def parse_number(value: str) -> float | None:
    """'120000' or '120,000' -> 120000.0; empty -> None."""
    value = str(value).strip().replace(",", "")
    if not value:
        return None
    return float(value)


def load_gold(gold_path: Path) -> pd.DataFrame:
    """Read the labelled posts and turn the cells into Python values.

    Rows without an ``is_data_role`` label are not labelled yet: skipped.
    """
    raw = pd.read_csv(gold_path, dtype=str, keep_default_na=False)

    gold = pd.DataFrame({"post_id": raw["post_id"].astype(int)})
    gold["is_data_role"] = raw["is_data_role"].apply(parse_bool)
    gold["skills"] = raw["skills"].apply(parse_list)
    gold["salary_min"] = raw["salary_min"].apply(parse_number)
    gold["salary_max"] = raw["salary_max"].apply(parse_number)
    gold["salary_currency"] = raw["salary_currency"].str.strip().str.upper()
    gold["salary_period"] = raw["salary_period"].str.strip().str.lower()

    labelled = gold[gold["is_data_role"].notna()].copy()
    logger.info("%d of %d gold posts are labelled", len(labelled), len(gold))
    return labelled


# ---------------------------------------------------------------------------
# 1. Data role
# ---------------------------------------------------------------------------


def classification_scores(truth: pd.Series, predicted: pd.Series) -> dict:
    """Accuracy, precision and recall for a True/False prediction."""
    true_positive = int((truth & predicted).sum())
    false_positive = int((~truth & predicted).sum())
    false_negative = int((truth & ~predicted).sum())

    predicted_positive = true_positive + false_positive
    actual_positive = true_positive + false_negative

    return {
        "accuracy": float((truth == predicted).mean()),
        "precision": true_positive / predicted_positive if predicted_positive else None,
        "recall": true_positive / actual_positive if actual_positive else None,
    }


# ---------------------------------------------------------------------------
# 2. Skills
# ---------------------------------------------------------------------------


def normalise_skill(skill: str) -> str:
    """Lower case, no spaces or punctuation: 'Python 3' -> 'python3'."""
    return re.sub(r"[^a-z0-9+#]", "", skill.lower())


def skill_scores(gold_skills: pd.Series, llm_skills: pd.Series) -> dict:
    """Precision and recall over all (post, skill) pairs together."""
    found = 0
    llm_total = 0
    gold_total = 0

    for true_list, llm_list in zip(gold_skills, llm_skills, strict=True):
        true_set = {normalise_skill(skill) for skill in true_list}
        llm_set = {normalise_skill(skill) for skill in llm_list}
        found += len(true_set & llm_set)
        llm_total += len(llm_set)
        gold_total += len(true_set)

    return {
        "precision": found / llm_total if llm_total else None,
        "recall": found / gold_total if gold_total else None,
    }


# ---------------------------------------------------------------------------
# 3. Salary
# ---------------------------------------------------------------------------


def same_amount(first: float | None, second: float | None) -> bool:
    """True if both are missing, or both present and within the tolerance."""
    if first is None or pd.isna(first):
        return second is None or pd.isna(second)
    if second is None or pd.isna(second):
        return False
    return abs(first - second) <= SALARY_TOLERANCE * max(abs(first), 1)


def salary_values_right(posts_with_both: pd.DataFrame) -> float | None:
    """Share of posts where min, max, currency AND period are all right.

    Only for posts where both the gold label and the LLM have a salary.
    """
    if posts_with_both.empty:
        return None

    right_count = 0
    for _, row in posts_with_both.iterrows():
        all_right = (
            same_amount(row["salary_min_gold"], row["salary_min_llm"])
            and same_amount(row["salary_max_gold"], row["salary_max_llm"])
            and row["salary_currency_gold"] == row["salary_currency_llm"]
            and row["salary_period_gold"] == row["salary_period_llm"]
        )
        if all_right:
            right_count += 1
    return right_count / len(posts_with_both)


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------


def add_report_rows(rows: list[dict], group: str, scores: dict, posts: int) -> None:
    """Flatten a dict of scores into report rows (group, metric, value)."""
    for metric, value in scores.items():
        if isinstance(value, dict):
            add_report_rows(rows, f"{group} / {metric}", value, posts)
        else:
            rows.append(
                {"field": group, "metric": metric, "value": value, "posts": posts}
            )


def evaluate_gold(
    gold_path: Path,
    extractions_path: Path,
    candidates_path: Path,
    report_path: Path,
) -> pd.DataFrame:
    """Compare gold labels, LLM answers and regex baseline; write the report."""
    gold = load_gold(gold_path)
    extractions = pd.read_parquet(extractions_path)
    candidates = pd.read_parquet(
        candidates_path, columns=["post_id", "has_role_keyword", "hdr_salary_text"]
    )

    merged = gold.merge(
        extractions, on="post_id", how="left", suffixes=("_gold", "_llm")
    ).merge(candidates, on="post_id", how="left")
    merged["is_data_role_llm"] = merged["is_data_role_llm"].fillna(False).astype(bool)
    merged["is_data_role_gold"] = merged["is_data_role_gold"].astype(bool)
    merged["skills_llm"] = merged["skills_llm"].apply(
        lambda skills: list(skills) if skills is not None else []
    )

    rows: list[dict] = []
    post_count = len(merged)

    add_report_rows(
        rows,
        "is_data_role / llm",
        classification_scores(merged["is_data_role_gold"], merged["is_data_role_llm"]),
        post_count,
    )
    add_report_rows(
        rows,
        "is_data_role / role keyword (phase 1)",
        classification_scores(merged["is_data_role_gold"], merged["has_role_keyword"]),
        post_count,
    )

    # Skills only make sense where both say it is a data role.
    both_data = merged[merged["is_data_role_gold"] & merged["is_data_role_llm"]]
    add_report_rows(
        rows,
        "skills / llm",
        skill_scores(both_data["skills_gold"], both_data["skills_llm"]),
        len(both_data),
    )
    # Salary: first "is there one?", then "are the values right?".
    gold_has_salary = merged["salary_min_gold"].notna()
    llm_has_salary = merged["salary_min_llm"].notna()
    regex_has_salary = merged["hdr_salary_text"].fillna("").str.strip() != ""
    add_report_rows(
        rows,
        "salary found / llm",
        classification_scores(gold_has_salary, llm_has_salary),
        post_count,
    )
    add_report_rows(
        rows,
        "salary found / regex (phase 1)",
        classification_scores(gold_has_salary, regex_has_salary),
        post_count,
    )
    with_both = merged[gold_has_salary & llm_has_salary]
    add_report_rows(
        rows,
        "salary values / llm",
        {"all right": salary_values_right(with_both)},
        len(with_both),
    )

    report = pd.DataFrame(rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_path, index=False)

    for _, row in report.iterrows():
        value = row["value"]
        shown = "-" if pd.isna(value) else f"{value:.0%}"
        logger.info(
            "%-45s %-12s %6s  (n=%d)", row["field"], row["metric"], shown, row["posts"]
        )
    logger.info("Report -> %s", report_path)
    return report


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    evaluate_gold(
        gold_path=config.GOLD_DIR / "gold_labels.csv",
        extractions_path=config.PROCESSED_DIR / "extractions_validated.parquet",
        candidates_path=config.PROCESSED_DIR / "candidates_parsed.parquet",
        report_path=config.GOLD_DIR / "gold_report.csv",
    )


if __name__ == "__main__":
    main()

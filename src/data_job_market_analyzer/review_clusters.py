"""Phase 4: export clusters for LLM naming and manual review.

Usage:
    uv run python scripts/review_clusters.py skills   # -> data/processed/skills_review.csv
    uv run python scripts/review_clusters.py titles   # -> data/processed/titles_review.csv

Edit the CSV by hand (fix `skill_canonical`, set `category`, set `keep`=0 to split),
then copy the validated rows into data/reference/.
"""

import logging
import sys

import pandas as pd

from jobmarket.config import PROCESSED_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def draft_skills() -> pd.DataFrame:
    """One row per skill variant; draft canonical = most frequent member of its cluster."""
    df = pd.read_parquet(PROCESSED_DIR / "skill_clusters.parquet")
    top = df.sort_values("count", ascending=False).groupby("cluster").first()["text"]
    df["skill_canonical"] = df["cluster"].map(top)
    df["category"] = ""
    df["keep"] = 1
    df["cluster_size"] = df.groupby("cluster")["text"].transform("size")
    df["cluster_total"] = df.groupby("cluster")["count"].transform("sum")
    return df.sort_values(["cluster_total", "cluster", "count"], ascending=[False, True, False])


def draft_titles() -> pd.DataFrame:
    """One row per title; draft family = most frequent title of its cluster ('Other' if noise)."""
    df = pd.read_parquet(PROCESSED_DIR / "title_clusters.parquet")
    top = df[df["cluster"] != -1].sort_values("count", ascending=False).groupby("cluster").first()["text"]
    df["role_family"] = df["cluster"].map(top).fillna("Other")
    return df.sort_values(["role_family", "count"], ascending=[True, False])


# TODO (optional): call Groq with the members of each cluster and ask
# "Are these all spellings of the same skill? Give a canonical name." Write the
# answer in a `llm_canonical` column and compare it with the draft during review.

if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "skills"
    if kind == "skills":
        out = draft_skills()
    elif kind == "titles":
        out = draft_titles()
    else:
        raise SystemExit("usage: review_clusters.py [skills|titles]")
    path = PROCESSED_DIR / f"{kind}_review.csv"
    out.to_csv(path, index=False)
    logger.info("Wrote %s (%d rows)", path, len(out))

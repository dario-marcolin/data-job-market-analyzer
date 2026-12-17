"""Phase 4: apply the skill dictionary and role families."""

import re

import pandas as pd

from data_job_market_analyzer.config import REFERENCE_DIR

_STRIP_CHARS = " ,;:()[]{}\"'`*"


def clean_skill_string(raw: str) -> str:
    """Rule-based cleanup: lowercase, trim punctuation, collapse spaces.

    Keeps '+', '#' and inner '.' because they are part of skill names
    (c++, c#, .net, node.js).
    """
    text = raw.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(_STRIP_CHARS)
    if text.endswith("."):
        text = text.rstrip(".")
    return text


def explode_titles(posts: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (post_id, role_title) from the `role_titles` list column.

    Real data stores several titles per post (list / numpy array in Parquet). Titles
    are lowercased and whitespace-collapsed. Falls back to a plain `role_title` column.
    """
    if "role_titles" in posts.columns:
        def as_list(value: object) -> list[str]:
            if value is None or isinstance(value, float):  # None or NaN
                return []
            if isinstance(value, str):
                return [value]
            return [str(v) for v in value if v is not None]

        df = posts[["post_id"]].assign(role_title=posts["role_titles"].map(as_list)).explode("role_title")
    else:
        df = posts[["post_id", "role_title"]].copy()
    df = df.dropna(subset=["role_title"])
    df["role_title"] = df["role_title"].astype(str).str.lower().str.split().str.join(" ")
    return df[df["role_title"] != ""].drop_duplicates().reset_index(drop=True)


def load_skill_dictionary() -> pd.DataFrame:
    """Load data/reference/skills_dictionary.csv (variant, canonical, category)."""
    return pd.read_csv(REFERENCE_DIR / "skills_dictionary.csv")


def apply_skill_dictionary(post_skills: pd.DataFrame, dictionary: pd.DataFrame) -> pd.DataFrame:
    """Fill skill_canonical and category by joining on the cleaned skill variant.

    Rows without a match keep skill_canonical = NaN so they can be counted and reviewed.
    """
    df = post_skills.copy()
    df["skill_variant"] = df["skill_raw"].fillna("").map(clean_skill_string)
    cols = ["skill_variant", "skill_canonical", "category"]
    return df.merge(dictionary[cols].drop_duplicates("skill_variant"), on="skill_variant", how="left")


def apply_role_families(posts: pd.DataFrame, families: pd.DataFrame) -> pd.DataFrame:
    """Assign role_family from role_title; unmatched rows become 'Other'.

    Expects one row per (post, title): pass the output of `explode_titles`.
    """
    df = posts.copy()
    df["_title_key"] = df["role_title"].fillna("").str.strip().str.lower()
    fam = families.assign(_title_key=families["role_title"].str.strip().str.lower())
    df = df.merge(fam[["_title_key", "role_family"]].drop_duplicates("_title_key"),
                  on="_title_key", how="left")
    df["role_family"] = df["role_family"].fillna("Other")
    return df.drop(columns="_title_key")


def unmapped_share(df: pd.DataFrame, column: str) -> float:
    """Share of rows where `column` is missing (coverage check for the data quality page)."""
    return float(df[column].isna().mean()) if len(df) else 0.0

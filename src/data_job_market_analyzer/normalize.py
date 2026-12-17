"""Phase 4: apply the skill dictionary and role families."""

import re

import numpy as np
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


# ---------------------------------------------------------------------------
# Role-family refinement (Phase 4): consistency + keyword rules on top of the LLM draft
# ---------------------------------------------------------------------------
_SENIORITY = re.compile(r"^(?:(?:senior|sr\.?|staff|lead|junior|jr\.?|principal)\s+)+")

# Ordered by priority. A title can match several families (then it is flagged ambiguous).
ROLE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("AI Engineer", re.compile(r"genai|gen ai|generative|\bllm|prompt engineer|\bai engineer|applied ai")),
    ("Data Engineer", re.compile(
        r"data engineer|analytics engineer|data architect|data platform|\betl\b|pipeline"
        r"|database (?:developer|engineer)|software engineer\W+data(?:\W|$)")),
    # scientist / researcher words come before ML keywords: "machine learning scientist" is a
    # scientist role where ML is only a modifier.
    ("Data Scientist", re.compile(
        r"scientist|researcher|data scien|statistician|biostatistic|bioinformatic"
        r"|computational (?:biolog|scien)|\bai research|\bml research|machine learning research")),
    ("ML Engineer", re.compile(
        r"machine learning|\bml\b|deep learning|computer vision|\bnlp\b|natural language"
        r"|mlops|neural|reinforcement learning|machine intelligence|speech")),
    ("Data Analyst", re.compile(r"analyst|business intelligence|\bbi\b|\banalytics\b(?! engineer)")),
]
_MULTI_ROLE = re.compile(r"[/&,(\[+]|\band\b")


def strip_seniority(title: str) -> str:
    """Lowercase a title and remove leading seniority words (senior, sr., staff, lead...)."""
    return _SENIORITY.sub("", title.strip().lower())


def title_key(title: str) -> str:
    """Grouping key: no seniority prefix, no trailing plural 's'."""
    t = re.sub(r"\s+", " ", strip_seniority(title))
    return t[:-1] if t.endswith("s") and not t.endswith("ss") else t


def rule_families(title: str) -> list[str]:
    """Role families whose keyword rule matches the title, in priority order."""
    t = strip_seniority(title)
    return [fam for fam, pattern in ROLE_RULES if pattern.search(t)]


def refine_role_families(draft: pd.DataFrame) -> pd.DataFrame:
    """Make an LLM draft consistent and apply keyword rules.

    Input columns: role_title, role_family, count. Output adds role_family_llm, source
    ('rule' or 'majority'), ambiguous, needs_review.

    A rule overrides the LLM. A row needs review when it names several roles (separator plus
    several matching families), or when the rule contradicts a *real* LLM family. A rule that
    only rescues a title the LLM left in "Other" is not flagged.
    """
    df = draft.copy()
    df["role_family_llm"] = df["role_family"]
    df["_key"] = df["role_title"].map(title_key)
    majority = (
        df.groupby(["_key", "role_family_llm"])["count"].sum().reset_index()
        .sort_values(["_key", "count"], ascending=[True, False])
        .drop_duplicates("_key").set_index("_key")["role_family_llm"]
    )
    df["_majority"] = df["_key"].map(majority)
    rules = df["role_title"].map(rule_families)
    has_rule = rules.map(len) > 0
    multi = df["role_title"].map(lambda t: bool(_MULTI_ROLE.search(t)))
    df["ambiguous"] = (rules.map(len) > 1) & multi
    df["source"] = np.where(has_rule, "rule", "majority")
    df["role_family"] = np.where(has_rule, rules.map(lambda r: r[0] if r else ""), df["_majority"])
    conflict = has_rule & (df["_majority"] != "Other") & (df["role_family"] != df["_majority"])
    df["needs_review"] = df["ambiguous"] | conflict
    return df.drop(columns=["_key", "_majority"])


# ---------------------------------------------------------------------------
# Skill-dictionary refinement (Phase 4): alias merges + one clean category per canonical
# ---------------------------------------------------------------------------
SKILL_CATEGORIES = [
    "language", "ml library", "deep learning framework", "cloud", "database", "data tool",
    "bi tool", "ml concept", "devops", "web framework", "os", "systems", "domain",
    "soft skill", "other",
]

# canonical -> canonical: the clustering/LLM left these as separate skills
CANONICAL_ALIASES: dict[str, str] = {
    "golang": "go",
    "ml": "machine learning", "ml models": "machine learning",
    "machine learning algorithms": "machine learning", "statistical learning": "machine learning",
    "ai/ml": "machine learning",
    "natural language processing": "nlp",
    "google cloud platform": "gcp",
    "artificial intelligence": "ai",
    "genai": "generative ai", "language model": "llm",
    "pyspark": "spark",
    "transformer": "transformers",
    "recommendation": "recommender systems",
    "algorithm": "algorithm design",
}

_CATEGORY_GROUPS: dict[str, list[str]] = {
    "language": ["python", "java", "scala", "c++", "typescript", "javascript", "go", "r", "node.js",
                 "clojure", "rust", "ruby", "c", "kotlin", "php", "c#", "haskell", "julia", "bash",
                 "swift", "erlang", "matlab", "sas", "sql"],
    "ml library": ["scikit-learn", "xgboost", "nltk", "spacy", "transformers",
                   "huggingface transformers", "opencv", "langchain", "langgraph", "openai"],
    "deep learning framework": ["tensorflow", "pytorch", "keras", "theano", "caffe"],
    "cloud": ["aws", "gcp", "azure", "s3", "ec2", "kinesis", "heroku", "lambda", "emr"],
    "database": ["postgresql", "elasticsearch", "redis", "mongodb", "redshift", "cassandra", "mysql",
                 "bigquery", "snowflake", "hbase", "nosql", "clickhouse", "vertica", "dynamodb",
                 "sql server", "postgis", "neo4j", "oracle", "solr", "lucene", "sqlalchemy"],
    "data tool": ["spark", "kafka", "hadoop", "airflow", "pandas", "numpy", "scipy", "etl", "hive",
                  "dbt", "celery", "data pipeline", "matplotlib", "bokeh", "d3.js", "jupyter", "flink",
                  "apache beam", "databricks", "presto", "dataflow", "excel", "web scraping",
                  "mapreduce", "stream processing", "rabbitmq", "zookeeper", "mesos", "storm", "ipython", "streaming",
                  "data visualization", "data crawling", "big data"],
    "devops": ["docker", "kubernetes", "terraform", "ansible", "jenkins", "git", "gitlab", "nginx",
               "prometheus", "ci/cd", "devops", "haproxy", "github", "puppet"],
    "web framework": ["react", "django", "rails", "flask", "fastapi", "angular", "vue", "redux",
                      "next.js", "react native", "graphql", "grpc", "api", "rest api", "rest", "express",
                      "spring boot", "webpack", "webassembly", "ember"],
    "os": ["linux", "unix", "nix", "ios", "android"],
    "bi tool": ["tableau", "looker"],
    "systems": ["distributed systems", "gpu", "cuda", "opencl", "hpc", "akka", "webgl", "opengl",
                "embedded systems", "microservices", "ros", "database scaling"],
    "domain": ["robotics", "bioinformatics", "computational biology", "geomatics", "photogrammetry",
               "computer science", "physics", "genomics", "graphics", "3d"],
}
_CATEGORY_GROUPS["ml concept"] = ["data engineering", "search", "agent", "graph"]
CATEGORY_BY_CANONICAL: dict[str, str] = {
    skill: cat for cat, skills in _CATEGORY_GROUPS.items() for skill in skills
}
_COMPOUND = re.compile(r"[/&,]|\band\b|\s\+\s|\+(?=[a-z])")


def refine_skill_dictionary(draft: pd.DataFrame, min_review_count: int = 5) -> pd.DataFrame:
    """Merge alias canonicals and give every canonical one clean category.

    Input columns: skill_variant, skill_canonical, category, count, status.
    Category = override table if the canonical is listed, else the category carrying the most
    mentions among the draft rows of that canonical, else 'other'.
    Adds skill_canonical_llm, category_llm, changed, compound, needs_review. A row needs review
    when the LLM gave no answer, when it is a frequent compound ("python/scala" -> one skill),
    or when its category is still 'other' and it is frequent enough to matter.
    """
    df = draft.copy()
    df["skill_canonical_llm"] = df["skill_canonical"]
    df["category_llm"] = df["category"].fillna("")
    df["skill_canonical"] = df["skill_canonical"].replace(CANONICAL_ALIASES)

    weight = (
        df[df["category_llm"] != ""].groupby(["skill_canonical", "category_llm"])["count"].sum()
        .reset_index().sort_values(["skill_canonical", "count"], ascending=[True, False])
        .drop_duplicates("skill_canonical").set_index("skill_canonical")["category_llm"]
    )
    fallback = df["skill_canonical"].map(weight).fillna("other")
    df["category"] = df["skill_canonical"].map(CATEGORY_BY_CANONICAL).fillna(fallback)

    df["changed"] = (df["skill_canonical"] != df["skill_canonical_llm"]) | (
        df["category"] != df["category_llm"]
    )
    df["compound"] = (
        df["skill_variant"].map(lambda v: bool(_COMPOUND.search(v)))
        & (df["skill_variant"] != df["skill_canonical"])
    )
    frequent = df["count"] >= min_review_count
    df["needs_review"] = (
        (df["status"] != "ok")
        | (df["compound"] & frequent)
        | ((df["category"] == "other") & frequent)
    )
    return df

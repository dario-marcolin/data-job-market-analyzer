"""Build the DuckDB file and expose shared queries."""

import logging

import duckdb
import pandas as pd

from jobmarket.config import DB_PATH, PROCESSED_DIR

logger = logging.getLogger(__name__)

TABLES = [
    "posts", "post_skills", "skill_clusters", "title_clusters",
    "post_embeddings", "fx_rates", "countries", "pipeline_log",
]


def build_database() -> None:
    """Load every Parquet file in data/processed into data/processed/jobs.duckdb."""
    DB_PATH.unlink(missing_ok=True)
    con = duckdb.connect(str(DB_PATH))
    for name in TABLES:
        path = PROCESSED_DIR / f"{name}.parquet"
        if path.exists():
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")
            logger.info("Loaded table %s", name)
        else:
            logger.warning("Missing %s, table skipped", path.name)
    con.close()


def query(sql: str, params: list | None = None) -> pd.DataFrame:
    """Run a read-only query against the app database."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()
